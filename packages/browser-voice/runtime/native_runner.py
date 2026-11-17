"""JSON lines native runners: a ready line, then one reply line per request.

Shared by native_asr.py (hex/worker.rs, apple_speech/worker.swift),
apple_cleanup.py (apple_cleanup/worker.swift), native_voice.py and
qwen_speechcpp.py: the one path that starts and stops a native runner. Native
diagnostics go to the transport's stderr, never the protocol.
"""

import json
import subprocess
import sys


def start(argv, **popen):
    """A runner with piped stdin and stdout, extra Popen options such as text or env passed through.

    A runner stays in the worker's process group and never uses start_new_session: the host retires a
    generation by signalling that group and frees its slot only once the group is empty.
    """
    return subprocess.Popen([str(part) for part in argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=sys.stderr, **popen)


def read_reply(process, label):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"{label} worker exited with {process.poll()}")
    reply = json.loads(line)
    if not isinstance(reply, dict):
        raise RuntimeError(f"{label} worker reply must be an object")
    return reply


def stop(process, quit=None, timeout=5):
    """Writes the optional quit line, closes the runner's input and waits for it, killing it if it does not exit."""
    try:
        if quit is not None:
            process.stdin.write(quit)
        process.stdin.close()
        process.wait(timeout=timeout)
    except Exception:
        process.kill()
        process.wait()
    finally:
        process.stdout.close()
