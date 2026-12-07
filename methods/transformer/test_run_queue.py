"""Tests for run_queue.py. Run: python -m unittest discover -s methods/transformer -v"""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_queue import run_parallel  # noqa: E402

PY = sys.executable


def job(name, code):
    """Queue job that runs a Python code string in a subprocess."""
    return (name, [PY, "-c", code])


class TestRunQueue(unittest.TestCase):
    """Tests for run_parallel: return codes, log files and GPU assignment."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_return_codes_and_logs(self):
        res = run_parallel([job("ok", "print('hello')"), job("bad", "raise SystemExit(3)")],
                           [None], self.tmp.name, poll=0.05, show=False)
        self.assertEqual(res, {"ok": 0, "bad": 3})
        with open(os.path.join(self.tmp.name, "ok.txt"), encoding="utf-8") as f:
            self.assertIn("hello", f.read())

    def test_two_gpus_run_in_parallel_with_own_device(self):
        code = "import os, time; time.sleep(1); print('dev=' + os.environ['CUDA_VISIBLE_DEVICES'])"
        t0 = time.time()
        res = run_parallel([job("a", code), job("b", code)], [0, 1], self.tmp.name, poll=0.05, show=False)
        self.assertLess(time.time() - t0, 1.8)
        self.assertEqual(res, {"a": 0, "b": 0})
        devs = set()
        for name in ("a", "b"):
            with open(os.path.join(self.tmp.name, f"{name}.txt"), encoding="utf-8") as f:
                devs.add(f.read().strip())
        self.assertEqual(devs, {"dev=0", "dev=1"})

    def test_jobs_after_deadline_are_skipped(self):
        res = run_parallel([job("a", "pass"), job("b", "pass")], [None], self.tmp.name,
                           deadline=time.time() - 1, poll=0.05, show=False)
        self.assertEqual(res, {"a": None, "b": None})


if __name__ == "__main__":
    unittest.main()
