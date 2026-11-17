"""The one native runner spawn and stop path: process group membership, quit and reap, and no other spawn site."""

import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest

from native_runner import start, stop


RUNTIME = Path(__file__).resolve().parent


class NativeRunnerTest(unittest.TestCase):
    def test_start_keeps_the_runner_in_the_callers_process_group(self):
        process = start([sys.executable, "-c", "import sys; sys.stdin.read()"])
        try:
            self.assertEqual(os.getpgid(process.pid), os.getpgrp(),
                             "the host retires a generation by signalling its process group")
        finally:
            stop(process)

    def test_stop_sends_the_quit_line_then_reaps(self):
        with tempfile.TemporaryDirectory() as root:
            received = Path(root) / "received"
            process = start([sys.executable, "-c",
                             "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.readline())", received])
            stop(process, quit=b"Q\n")
            self.assertEqual(process.returncode, 0)
            self.assertEqual(received.read_bytes(), b"Q\n")
            self.assertTrue(process.stdin.closed)
            self.assertTrue(process.stdout.closed)

    def test_stop_kills_a_runner_that_ignores_eof_after_its_timeout(self):
        process = start([sys.executable, "-c", "import time; time.sleep(60)"])
        started = time.monotonic()
        stop(process, timeout=0.2)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        self.assertLess(time.monotonic() - started, 10)
        self.assertTrue(process.stdout.closed)

    def test_no_other_runtime_module_spawns_a_process(self):
        spawners = [path.name for path in sorted(RUNTIME.glob("*.py"))
                    if path.name != "native_runner.py" and not path.name.startswith("test_")
                    and "Popen" in path.read_text(encoding="utf-8")]
        self.assertEqual(spawners, [], "start runners through native_runner.start so they stay in the worker's group")


if __name__ == "__main__":
    unittest.main()
