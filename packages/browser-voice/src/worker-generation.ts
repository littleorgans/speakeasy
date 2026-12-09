import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomUUID } from "node:crypto";
import { MAX_HEADER_BYTES, MAX_PCM_BYTES, SETUP_PROTOCOL_VERSION } from "./setup-protocol.ts";

export class SetupWorkerError extends Error {
  readonly rawText: string | undefined;
  constructor(message: string, rawText?: string) {
    super(message);
    this.name = "SetupWorkerError";
    this.rawText = rawText;
  }
}

export type Header = Record<string, unknown>;
export function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** SIGTERM first; the group gets SIGKILL once this grace has passed. */
export const RETIRE_GRACE_MS = 250;
const GROUP_POLL_MS = 10;

type Pending = {
  id: number; operation: string; type: string;
  resolve(header: Header): void; reject(error: Error): void; timer: NodeJS.Timeout;
};
export type WorkerGenerationOptions = {
  setupId: string; pythonPath: string; workerPath: string; onStderr(chunk: Buffer): void;
};

/** Whether any process in the group remains; a group that cannot be probed counts as alive. */
function groupAlive(pgid: number): boolean {
  try { process.kill(-pgid, 0); return true; }
  catch (error) { return (error as NodeJS.ErrnoException).code !== "ESRCH"; }
}

/**
 * One Python worker process group, from spawn to complete retirement. Python
 * leads its own group and every native runner it starts stays in it, so
 * retirement signals the group and settles only once the group is empty.
 */
export class WorkerGeneration {
  /** Generation identity on the wire. */
  readonly id = randomUUID();
  /** Settles once the leader's stdio closed and no process in its group remains. */
  readonly retired: Promise<void>;
  readonly #setupId: string;
  readonly #child: ChildProcessWithoutNullStreams;
  #settle!: () => void;
  #buffer = Buffer.alloc(0);
  #pending: Pending | undefined;
  #failure: Error | undefined;
  #nextId = 0;
  #leaderClosed = false;
  /** When SIGKILL replaces SIGTERM; set once retirement starts. */
  #killAt: number | undefined;

  constructor({ setupId, pythonPath, workerPath, onStderr }: WorkerGenerationOptions) {
    this.#setupId = setupId;
    this.retired = new Promise<void>((resolve) => { this.#settle = resolve; });
    // A separate lifetime pipe stays observable while Python is blocked in a backend call.
    const child = spawn(pythonPath, ["-B", "-u", workerPath,
      "--setup", setupId, "--generation", this.id, "--parent-fd", "3"],
      { stdio: ["pipe", "pipe", "pipe", "pipe"],
      // Its own process group: retirement reaches every runner it starts, busy ones included.
      detached: true });
    this.#child = child;
    child.stdout.on("data", (chunk: Buffer) => this.#receive(chunk));
    child.stderr.on("data", onStderr);
    child.stdin.on("error", (error) => this.retire(error));
    child.stdout.on("error", (error) => this.retire(error));
    child.stdout.on("end", () => this.retire(new SetupWorkerError("worker protocol pipe closed")));
    child.on("error", (error) => this.retire(error));
    child.on("exit", () => { this.#failure ??= new SetupWorkerError("worker exited"); });
    child.on("close", (code, signal) => {
      this.#leaderClosed = true;
      const pending = this.#pending;
      this.#pending = undefined;
      if (pending) {
        clearTimeout(pending.timer);
        pending.reject(this.#failure ?? new SetupWorkerError(`worker exited (${signal ?? code})`));
      }
      // Runners may outlive their leader; the group still retires.
      this.retire(this.#failure ?? new SetupWorkerError("worker exited"));
    });
  }

  get failure(): Error | undefined { return this.#failure; }

  request(operation: string, type: string, fields: Header, body: Buffer, timeoutMs: number): Promise<Header> {
    if (this.#failure) return Promise.reject(this.#failure);
    const id = ++this.#nextId;
    const header = Buffer.from(JSON.stringify({ ...fields, version: SETUP_PROTOCOL_VERSION, generation: this.id,
      id, setupId: this.#setupId, operation, pcmBytes: body.length }), "utf8");
    if (header.length > MAX_HEADER_BYTES) throw new SetupWorkerError("request exceeds header limit");
    const prefix = Buffer.alloc(4);
    prefix.writeUInt32LE(header.length);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.retire(
        new SetupWorkerError(`${operation} timed out after ${timeoutMs} ms`)), timeoutMs);
      this.#pending = { id, operation, type, resolve, reject, timer };
      this.#child.stdin.write(Buffer.concat([prefix, header, body]), (error) => { if (error) this.retire(error); });
    });
  }

  /** Idempotent: SIGTERM to the group, SIGKILL after the grace, repeated until the group is empty. */
  retire(error: Error): void {
    this.#failure ??= error;
    if (this.#killAt !== undefined) return;
    this.#killAt = performance.now() + RETIRE_GRACE_MS;
    this.#signal("SIGTERM");
    this.#poll();
  }

  // Ref'd on purpose: once the leader is gone no watchdog remains, so the host must stay until the group is empty.
  #poll(): void {
    const pid = this.#child.pid;
    if (this.#leaderClosed && (pid === undefined || !groupAlive(pid))) {
      this.#settle();
      return;
    }
    if (performance.now() >= this.#killAt!) this.#signal("SIGKILL");
    setTimeout(() => this.#poll(), GROUP_POLL_MS);
  }

  /** Signals the worker's process group, so native runners it started end with it. */
  #signal(signal: NodeJS.Signals): void {
    if (this.#child.pid === undefined) return void this.#child.kill(signal);
    try { process.kill(-this.#child.pid, signal); } catch { /* The group already ended. */ }
  }

  #receive(chunk: Buffer): void {
    if (this.#failure) return;
    try {
      if (!this.#pending) throw new Error("unsolicited reply");
      this.#buffer = Buffer.concat([this.#buffer, chunk]);
      while (this.#buffer.length >= 4) {
        const length = this.#buffer.readUInt32LE();
        if (length === 0 || length > MAX_HEADER_BYTES) throw new Error("invalid reply length");
        if (this.#buffer.length < length + 4) return;
        const json = new TextDecoder("utf-8", { fatal: true }).decode(this.#buffer.subarray(4, length + 4));
        const reply: unknown = JSON.parse(json);
        // Only a voice's audio reply carries PCM after its header.
        const pcmBytes = record(reply) && reply.type === "audio" ? reply.pcmBytes : 0;
        if (!Number.isSafeInteger(pcmBytes) || (pcmBytes as number) < 0 || (pcmBytes as number) > MAX_PCM_BYTES) {
          throw new Error("invalid reply PCM length");
        }
        if (this.#buffer.length < length + 4 + (pcmBytes as number)) return;
        const pcm = Buffer.from(this.#buffer.subarray(length + 4, length + 4 + (pcmBytes as number)));
        this.#buffer = this.#buffer.subarray(length + 4 + (pcmBytes as number));
        const pending = this.#pending;
        if (!record(reply) || !pending || reply.version !== SETUP_PROTOCOL_VERSION || reply.generation !== this.id
          || reply.id !== pending.id || reply.setupId !== this.#setupId
          || reply.operation !== pending.operation || reply.pcmBytes !== pcmBytes) throw new Error("reply envelope mismatch");
        if (reply.type === "error") {
          if (typeof reply.error !== "string" || (reply.rawText !== undefined && typeof reply.rawText !== "string")) {
            throw new Error("invalid worker error");
          }
          this.retire(new SetupWorkerError(reply.error, reply.rawText as string | undefined));
          return;
        }
        if (reply.type !== pending.type) throw new Error("unexpected reply type");
        this.#pending = undefined;
        clearTimeout(pending.timer);
        pending.resolve(pending.type === "audio" ? { ...reply, pcm } : reply);
        if (this.#buffer.length) throw new Error("unsolicited reply bytes");
      }
    } catch (error) {
      this.retire(new SetupWorkerError(error instanceof Error ? error.message : String(error)));
    }
  }
}
