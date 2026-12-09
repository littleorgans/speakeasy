# Adding a model to the road test

The road test page lists every local speech in setup and every local voice
the host knows. Add a model to the registry below and it appears in the
page, and speech in setups also appear in the prompt reader comparison.

## Start the road test

From the repo root:

```sh
pnpm road-test
```

It serves `http://127.0.0.1:4870/` with no further setup:

- Voices load from `models/tts` under the repo root.
- Speech in setups read their paths from `models/road-test-runtime.json`
  (gitignored, one per machine). If it is missing, the page still opens; the
  console names the file and each setup that needs it shows
  "needs setup: setup runtime file missing". The sherpa CPU setups need no
  entry: they read `models/sherpa`.

Flags after `pnpm road-test --` or environment values override either default:
`--setup-runtime` / `SPEAKEASY_SETUP_RUNTIME` and `--output-root` /
`SPEAKEASY_OUTPUT_ROOT`. The port works the same way, `pnpm road-test -- --port 4873`:
a flag given twice takes its last value.

### The setup runtime file

JSON with absolute server paths only; `road-test-runtime.example.json` in this
package shows every entry. Omit a setup to leave it unavailable.

- `python.<setup id>`: `pythonPath` (the interpreter that runs
  `runtime/worker.py`) and `modelPath` (file or snapshot directory; none
  where the system manages the weights, as for `apple/speech`), plus
  `libraryPath` for `qwen/context` or `runnerPath` for `hex/unified`.
  Optional `loadTimeoutMs` and `operationTimeoutMs`, positive integers,
  default 120000.
- `cpu.modelRoot`: the directory holding `parakeet-ultra-sherpa-onnx-int8`,
  shared by every sherpa CPU setup; defaults to `models/sherpa`.
- `voices.<voice id>`: `pythonPath` for a worker voice (Speech out below),
  plus `runnerPath` where its backend drives a native binary. Optional
  `loadTimeoutMs` and `operationTimeoutMs` as above. Its weights come from the
  output root, so no model path. Without an entry the voice shows
  "needs setup: Voice runtime is not configured".
- `cleanups.<cleanup model id>`: `pythonPath`, plus `modelPath` (snapshot
  directory) for `superwhisper/s1-mini` or `runnerPath` for
  `apple/foundation-models`, whose weights the system manages (Text cleanup
  below). Optional `loadTimeoutMs` (default 120000) and `operationTimeoutMs`
  (default 20000).

Unknown setups or fields are refused at startup.

## Speech in

1. Add an entry to `runtime/setups.json`. Required: `id`, `label`, `card`,
   `model`, `revision`, `runtime`, `controls`, `operation` (`transcribe`) and
   `maxSamples`. `card.runtime` is the plain text runtime line on the model
   card; `card.transcript` is `final` or `partials` (Live words below);
   `card.terms` is one short line wherever the licence is not plainly
   permissive (never drop a model for its licence; show it). The card's size is
   measured from the configured model files. A setup with `baseSetup` also
   loads that setup: it is ready only when its base is, and its size counts both.
2. Add the id to `SETUP_IDS` in `src/setup-protocol.ts`, in manifest order.
3. Recompute the manifest pin in `src/setup-registry.ts`
   (`SETUP_MANIFEST_SHA256`, the SHA256 of `JSON.stringify` of the parsed file).
4. Give it a backend. Python backends live in `runtime/<name>.py` with a
   `Backend` class (`load`, `transcribe`, `close`); register it in `BACKENDS` in
   `runtime/worker.py` and `PYTHON_WORKERS` in `src/setup-workers.ts`. A native
   binary goes behind a Python backend; `runtime/native_asr.py` is the
   example. Start and stop it only through `runtime/native_runner.py`, which
   keeps it in the worker's process group so retirement reaches it. Check a model file against its pin with `file_sha256` in
   `runtime/pins.py`: it hashes the file in full once, then trusts the
   cached digest under `~/Library/Caches/speakeasy/sha256/` while the path,
   size and modification time stay the same. Every transcribe.cpp setup shares its worker: add it to `SETUPS`
   there with its model pin and worker mode (`--whole=` modes in
   `runtime/hex/whole.rs`). Its build script builds into a directory of its own under
   `~/Library/Caches/speakeasy/`; after a change to `runtime/hex/worker.rs`,
   rebuild to a new directory and point `runnerPath` at it, so a running
   server keeps the binary it started with. Apple setups share one worker the
   same way, through `--module=` (`runtime/apple_speech/worker.swift`).
5. Teach `src/server-options.ts` its files: a native path beyond the model goes
   in `EXTRA_LOCATIONS`, and `inspectSetupReadiness` checks the files exist.
   A model the system manages (no file to pin or size) goes in
   `SYSTEM_MANAGED` and sets `card.size` to the text its card shows.
6. Add its paths to `models/road-test-runtime.json` and to
   `road-test-runtime.example.json`, restart, and try it in the page.

A sherpa CPU setup with another fixed word list (`tm/today` beside
`sweep/score-2`) needs no backend or paths: add its preset, with the list and
its SHA256, to `CPU_PRESETS` in `src/transcriber.ts`, and the same list under
`controls.list` in its manifest entry. Each CPU setup runs in a child of its own.

### Live words

A setup whose engine truly streams sets `card.transcript` to `partials` and
gets an entry in `LIVE_STREAMS` in `src/live-settings.ts`, with the streaming
settings it exposes: each an id, label, one line note, the offered values and
the default, which is today's behaviour. Offer only values a take has shown
to hold. The page's Live words choice sits under Speech in: Off, or any live
stream, paired with any final setup (each runs in its own worker, and the
final pass waits for the live stream to settle). It defaults to the setup's
own stream, a `baseSetup`'s stream, or Off.

While the owner holds the key, the page streams the take's mic frames over
the `/live-words` socket, naming the live model and its settings; the host
refuses values not offered, answers with the stream and settings it applied,
then feeds the worker whenever it is free. The page shows the words one tone
quieter until the final text replaces them, and lists each update in the
take's revision trail. The final is still the final setup's full pass on the
whole take. The backend adds `feed(samples, start, settings)`: `start` opens
a fresh stream with `settings` (absent means the defaults; the backend checks
the same offered values), and it returns `stable` (settled text), `tentative`
(text the model may still change) and `processingMs`. Feed whole engine chunks
and keep a remainder for the next call (`stream_settings` in
`runtime/parakeet.py`, the 2,560 sample feeds in `runtime/hex/worker.rs`).
Never fake partials by decoding the growing take again: an engine that only
gives final text keeps `final`.

### Final settings

A setting of the whole take pass, chosen per take with no model reload, gets
an entry in `FINAL_SETUPS` in `src/final-settings.ts`, in the live settings
shape; pin the same values under the setup's `controls`. The page shows the
settings under Speech in only for that setup. Each take sends them as the
comparison's `settings` (`{ "<setup id>": { "<setting>": value } }`, a query
parameter beside `setupIds`, or a field of a saved take request); the host
fills defaults, refuses values not offered, passes them to the worker and
records them in the row, and the page names them with the take. The backend's
`transcribe(samples, settings)` checks the same values. Cohere's Names (Off,
Gentle 1.25, Strong 2.5) is the example: `runtime/native_asr.py` sends a
nonzero bias as the worker's `B` take, Off as today's `T` take, and
`runtime/hex/whole.rs` passes it to `runtime/hex/cohere-sequence-bias.patch`,
which `runtime/hex/build.py` applies to transcribe.cpp.

## Speech out

Every voice reads back through one sentence pipeline
(`packages/speech-io/src/tts/stream.ts`): it plans a short first part, then
whole sentences, and asks the voice to synthesize one part at a time, so
every voice streams by sentence. A sherpa-onnx `vits` or `kokoro` voice runs
in process on the CPU. Any other runtime (MLX, Core ML, a native binary) is a
worker voice: the same Python worker as speech in, answering `speak`.

1. Pin the payload files (name, bytes, SHA256; names may include a
   subdirectory) in `LOCAL_TTS_MODELS` in `packages/speech-io/src/tts/models.ts`.
   A worker voice uses `family: "worker"` with its `sampleRate`, `numSpeakers`
   and `attribution`; these pins are the only ones, as the worker receives
   them to attest the files before loading. A runtime that takes phonemes
   names the sherpa voice whose Piper Plus frontend the host borrows in
   `phonemesFrom`; readiness then checks that voice's files too.
2. Add the browser choice to `LOCAL_OUTPUT_MODELS` in
   `packages/speech-io/src/tts/catalogue.ts`: `id`, `label`, `runtime` (the
   card's runtime line), voices, sample rate and licence, plus `terms`, a
   short card line, wherever the licence is not plainly permissive. The card's size is
   the sum of the pinned file bytes. A worker voice numbers its `speakerId`s
   from 0 in list order; the worker receives the voice `id`.
3. Put the payload under the output root and restart. A payload pinned with
   `hub` (repo and revision) lives under `~/Library/Caches/speakeasy/tts/`
   instead, whatever the output root, so a download never lands in a repo.

A worker voice also needs:

4. A backend: a `Backend` taking `setupId`, `modelPath` and `files`, with
   `load` (attest with `runtime/pins.py`, then load) and
   `speak(text, voice, speed)`, returning little endian Float32 `samples`
   bytes, `sampleRate` and `processingMs` for one part. Register it in
   `BACKENDS` and `VOICES` in `runtime/worker.py`. A Python runtime gets its
   own `runtime/<name>.py` (`runtime/kokoro_mlx.py` is the example). A native
   runner that speaks the fast-tts frame protocol needs only a `spec` line in
   `runtime/native_voice.py` (with `warmup` text where its first synthesis
   loads its models, so Model start counts that load), its source and a `build.py` under
   `runtime/<name>/` that builds into `~/Library/Caches/speakeasy/<name>/`,
   and `runnerPath` in the runtime file.
5. For a Python runtime, a pinned environment: freeze it to
   `runtime/requirements-<name>.txt`, build it under
   `~/Library/Caches/speakeasy/browser-voice-switch/environments/` with `uv`,
   then run `python -m compileall` on its site packages once; the worker
   starts Python with `-B`, so without compiled bytecode every start
   recompiles the libraries (30 s instead of 3 s for Kokoro MLX).
6. Its interpreter under `voices` in `models/road-test-runtime.json` and in
   `road-test-runtime.example.json`; a native runner also needs its id in
   `VOICE_EXTRA_LOCATIONS` in `src/server-options.ts`. The bridge needs only
   the standard library of Python 3.11 or later.

Every voice streams by sentence, as the pipeline does. A runtime that could
stream within a sentence (Pocket's frames, libpiper's decoder chunks) still
returns each part whole: the worker replies once per request.

### Voice settings

A voice with per reading controls declares them as `settings` on its
`LOCAL_OUTPUT_MODELS` entry (`packages/speech-io/src/settings.ts` holds the
kinds: choice, text, integer; `src/tts/qwen-voices.ts` is the example): each
an id, label, one line note, offered values and default, which is today's
behaviour. Offer only values a reading has shown to work. `group: "sampling"`
puts a control under the page's closed Sampling disclosure, `disabledBy`
names a boolean setting that makes it step aside, and `pipeline` marks one the
host's sentence planner consumes (`firstClause`) rather than the voice.

Settings travel beside the portable selection, never in it, and are never
saved. The page sends only values off their default on `speak-sample`; the
host refuses unknown ids or unoffered values (`SETTINGS_INVALID`), fills the
defaults, echoes them on `sample-accepted` and binds them into every segment's
request. The backend declares `takes_settings = True` and gains
`speak(text, voice, speed, settings)`; the worker refuses settings for a
backend without it. Map a setting at its default to exactly the request the
backend sent before, so a reading with nothing changed stays byte identical.

### Voice copy references

A voice copy model lists synthetic picks, each with its pinned `file` in the
payload and exact `transcript`, and a `recording` voice. The host reads a
pick's WAV, checks its pin and sends it as the reference; the owner's
recording uploads to `POST /speech-output/references?sampleRate=` (Float32
mono, 1 to 30 s, 16 to 96 kHz), stays in host memory only (four at most,
`DELETE /speech-output/references/<id>` forgets it) and a reading names it by
id with its transcript (`REFERENCE_MISSING` once the host no longer holds it).
The backend declares `takes_reference = True` and gains
`speak(text, voice, speed, settings, reference)`, where reference holds
`samples`, `sampleRate`, `sha256` and `transcript` (null when none applies).

## Text cleanup

After a final shows, the page may send its text for cleanup under Speech in:
Off, S1-mini by Superwhisper or Apple Foundation Models. The cleaned text
replaces the final on the page only; readback keeps the final, and cleanup
takes no audio lease, so the voice never waits on it.

- **Registry:** `CLEANUP_MODELS` in `src/text-cleanup.ts`: id, label, card
  and declared settings (`packages/speech-io/src/settings.ts`; a text setting
  with `lines` shows as a box). Cleanup ids are never setups; add a new one to
  `CLEANUP_MODEL_IDS` and to `TEXT_CLEANUPS` and `BACKENDS` in
  `runtime/worker.py`.
- **Routes:** `GET /prompt-reader/cleanups` lists the models with their
  readiness; `POST /prompt-reader/cleanups` takes `{ requestId, modelId, text,
  settings?, earlier? }` and answers `complete` with the text and timings, or
  `skipped` with a code and a fixed reason. A model with no settings refuses
  `settings` and `earlier`; `earlier` needs the `earlier` setting on. One
  request runs per model and one waits; a third gets 429.
- **Backend:** a `Backend` with `load()` and `cleanup(text)`, or, with
  `takes_context = True`, `cleanup(text, instruction, names, earlier)`. Raise
  a failure the page may show as `"<code>: <fixed text>"`, code `unavailable`,
  `load`, `execution` or `limit`; never put take text in an error. Any other
  error shows as "the model did not load" or "the model failed".
- **Runtime:** the `cleanups` section of the setup runtime file (above).

The one setup step each model needs, from the repo root:

- **S1-mini by Superwhisper** (`runtime/s1_mini.py`) runs in the cleanup
  environment (`requirements-cleanup.txt`, Python 3.13.2), on the first party
  snapshot pinned at `88f6b15896c73bbb13a3b596e0afe8ea0d5150b4` with its
  LICENSE and NOTICE. Download it once with that environment:

  ```sh
  $ENV/bin/python -I -B -c 'from huggingface_hub import snapshot_download; print(snapshot_download("superwhisper/s1-mini", revision="88f6b15896c73bbb13a3b596e0afe8ea0d5150b4", allow_patterns=["*.json","*.jinja","*.txt","*.safetensors","LICENSE","NOTICE"]))'
  ```

  Then set `cleanups."superwhisper/s1-mini".modelPath` to the printed path
  and `pythonPath` to `$ENV/bin/python`. No token is needed. The licence asks
  that the name stay "S1-mini" by "Superwhisper".
- **Apple Foundation Models** (`runtime/apple_cleanup.py` over
  `runtime/apple_cleanup/worker.swift`) needs macOS 27 with Apple
  Intelligence on. Build the worker:

  ```sh
  python3 packages/browser-voice/runtime/apple_speech/build.py --worker cleanup --out ~/Library/Caches/speakeasy/apple-cleanup/$(shasum -a 256 packages/browser-voice/runtime/apple_cleanup/worker.swift | cut -c1-8)
  ```

  Then set `cleanups."apple/foundation-models".runnerPath` to the printed
  worker path and `pythonPath` to any Python 3.11 or later (the cleanup
  environment's will do). Whether Apple Intelligence is on is known only at
  load; the page then says "Cleanup skipped: Apple Intelligence is off".

## Check

`pnpm typecheck && pnpm test` from the repo root. The registry tests pin the
setup ids and revisions, so update them with the new entry. Backends have
standard library tests:
`python3 -m unittest discover -s packages/browser-voice/runtime` (the Ultra
cleanup tests need the cleanup environment's Python 3.13.2); with
`clang++` installed, `test_cohere_bias.py` also compiles the patch's names bias
selector and checks it.
