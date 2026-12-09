import { after, before, test, type TestContext } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sha256 } from "./setup-protocol.ts";
import { assertExited, BUSY_RUNNER, BUSY_RUNNER_TEST_TIMEOUT_MS, markerPid, NATIVE_WORKER, parentPid, PYTHON }
  from "./setup-worker-test-fixtures.ts";
import { RETIRE_GRACE_MS, WorkerGeneration, type Header } from "./worker-generation.ts";

let directory: string;
let workerPath: string;
let runnerPath: string;
before(async () => {
  directory = await mkdtemp(join(tmpdir(), "speakeasy-worker-generation-"));
  workerPath = join(directory, "native_worker.py");
  runnerPath = join(directory, "busy_runner");
  await writeFile(workerPath, NATIVE_WORKER);
  await writeFile(runnerPath, `#!${PYTHON}\n${BUSY_RUNNER}`, { mode: 0o755 });
});
after(() => rm(directory, { recursive: true, force: true }));

type Busy = { generation: WorkerGeneration; transcribing: Promise<Header>; runnerPid: number; pythonPid: number };

/** A loaded generation whose busy runner is mid transcribe; cleanup kills whatever a failing test leaves. */
async function busyGeneration(t: TestContext, { holdStderr = false, timeoutMs = 3000 } = {}): Promise<Busy> {
  const marker = join(directory, `${t.name.replace(/\W+/g, "-")}.pid`);
  process.env.BUSY_RUNNER_MARKER = marker;
  process.env.BUSY_RUNNER_IGNORE_TERM = "1";
  if (!holdStderr) process.env.BUSY_RUNNER_DROP_STDERR = "1";
  t.after(() => {
    delete process.env.BUSY_RUNNER_MARKER; delete process.env.BUSY_RUNNER_IGNORE_TERM;
    delete process.env.BUSY_RUNNER_DROP_STDERR;
  });
  const generation = new WorkerGeneration({ setupId: "apple/speech", pythonPath: PYTHON, workerPath, onStderr() {} });
  let group: number | undefined;
  // Kill the group before awaiting retirement, so a regressed escalation cannot hang cleanup or leak a runner.
  t.after(async () => {
    generation.retire(new Error("test over"));
    if (group !== undefined) try { process.kill(-group, "SIGKILL"); } catch { /* Already empty. */ }
    await generation.retired;
  }, { timeout: BUSY_RUNNER_TEST_TIMEOUT_MS });
  await generation.request("load", "ready", { options: { runnerPath } }, Buffer.alloc(0), 3000);
  const body = Buffer.from(new Float32Array([0.5]).buffer);
  const transcribing = generation.request("transcribe", "result", { sampleRate: 16000, channels: 1, sampleCount: 1,
    pcmBytes: body.length, sha256: sha256(body) }, body, timeoutMs);
  // Observed by each test; this only keeps an early rejection from going unhandled.
  transcribing.catch(() => {});
  const runnerPid = await markerPid(marker);
  group = parentPid(runnerPid);
  return { generation, transcribing, runnerPid, pythonPid: group };
}

const timeout = { timeout: BUSY_RUNNER_TEST_TIMEOUT_MS };

test("retired waits for a busy runner that ignores SIGTERM and holds no transport pipe", timeout, async (t) => {
  const { generation, transcribing, runnerPid, pythonPid } = await busyGeneration(t);
  generation.retire(new Error("retire now"));
  await generation.retired;
  assertExited(pythonPid);
  assertExited(runnerPid);
  await assert.rejects(transcribing, /retire now/);
});

test("retired waits for a busy runner that ignores SIGTERM and holds stderr", timeout, async (t) => {
  const { generation, transcribing, runnerPid, pythonPid } = await busyGeneration(t, { holdStderr: true });
  generation.retire(new Error("retire now"));
  await generation.retired;
  assertExited(pythonPid);
  assertExited(runnerPid);
  await assert.rejects(transcribing, /retire now/);
});

test("a leader that exits on its own fails the request and still retires the whole group", timeout, async (t) => {
  const { generation, transcribing, runnerPid, pythonPid } = await busyGeneration(t);
  process.kill(pythonPid, "SIGKILL");
  await assert.rejects(transcribing, /worker (exited|protocol pipe closed)/);
  await generation.retired;
  assertExited(runnerPid);
  assert.ok(generation.failure);
});

test("a request deadline retires the group", timeout, async (t) => {
  const { generation, transcribing, runnerPid } = await busyGeneration(t, { timeoutMs: 200 });
  await assert.rejects(transcribing, /transcribe timed out after 200 ms/);
  await generation.retired;
  assertExited(runnerPid);
});

test("retire is idempotent and retired settles once", timeout, async (t) => {
  const { generation, runnerPid, pythonPid } = await busyGeneration(t);
  const kill = t.mock.method(process, "kill");
  const groupSignals = () => kill.mock.calls.filter(({ arguments: [pid] }) => pid === -pythonPid)
    .map(({ arguments: [, signal] }) => signal);
  let settled = 0;
  void generation.retired.then(() => { settled += 1; });
  generation.retire(new Error("first"));
  generation.retire(new Error("second"));
  await generation.retired;
  assertExited(runnerPid);
  const atRetired = groupSignals();
  assert.deepEqual(atRetired.filter((signal) => signal === "SIGTERM"), ["SIGTERM"], "one SIGTERM for two retires");
  assert.ok(atRetired.includes("SIGKILL"), "a runner that ignores SIGTERM needs the escalation");
  generation.retire(new Error("third"));
  await new Promise((resolve) => setTimeout(resolve, RETIRE_GRACE_MS * 2));
  assert.deepEqual(groupSignals(), atRetired, "no signal reaches the group once it is empty");
  assert.equal(settled, 1);
  assert.equal(generation.failure?.message, "first");
});
