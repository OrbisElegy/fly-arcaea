import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import traceback
import unittest
from uuid import uuid4

from flyarcaea.training.status import read_status, StatusSession, TrainingBusy


class StatusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "archive"
        self.serial = "test:" + uuid4().hex

    def test_idle_query_does_not_create_directories(self):
        self.assertEqual(read_status(self.root, self.serial)["run_state"], "idle")
        self.assertFalse(self.root.exists())

    def test_restart_preserves_chart_level_and_archive(self):
        record = {"title": "Arcahv", "difficulty_class": "PRE", "display_level": "7+"}
        with StatusSession(self.root, self.serial) as first:
            first.update(phase="playing", chart=record, last_action="start")
            path = first.record_episode(record)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
            self.assertEqual(read_status(self.root, self.serial), first.snapshot)
        finished = read_status(self.root, self.serial)
        self.assertEqual(finished["run_state"], "completed")
        self.assertEqual(finished["last_episode"], record)
        with StatusSession(self.root, self.serial) as second:
            latest = read_status(self.root, self.serial)
            self.assertNotEqual(second.run_id, first.run_id)
            self.assertEqual(latest["episode_count"], 0)
            self.assertTrue(latest["active"])
        self.assertEqual(json.loads((first.run_dir / "status.json").read_text(encoding="utf-8")), finished)

    def test_failed_run_preserves_last_phase(self):
        with self.assertRaisesRegex(ValueError, "invalid screen"):
            with StatusSession(self.root, self.serial) as session:
                session.update(phase="selecting")
                raise ValueError("invalid screen")
        state = read_status(self.root, self.serial)
        self.assertEqual((state["run_state"], state["phase"]), ("failed", "selecting"))
        self.assertIn("invalid screen", state["error"])

    def test_multiple_readers_observe_complete_revisions(self):
        errors = []
        stop = threading.Event()
        def query():
            try:
                while not stop.is_set():
                    state = read_status(self.root, self.serial)
                    self.assertEqual(state["run_state"], "running")
                    self.assertEqual(state["chart"]["title"], state["last_action"])
            except Exception:
                errors.append(traceback.format_exc())

        with StatusSession(self.root, self.serial) as session:
            session.update(chart={"title": "0"}, last_action="0")
            readers = [threading.Thread(target=query) for _ in range(3)]
            for reader in readers:
                reader.start()
            try:
                for i in range(30):
                    session.update(chart={"title": str(i)}, last_action=str(i))
            finally:
                stop.set()
                for reader in readers:
                    reader.join()
        self.assertEqual(errors, [])

    def test_process_death_is_visible_and_releases_serial_across_archive_roots(self):
        program = """
import sys
import os
from flyarcaea.training.status import StatusSession
with StatusSession(sys.argv[1], sys.argv[2]) as session:
    session.update(phase='playing')
    session.record_episode({'outcome': 'TRACK LOST'})
    print(session.run_id, flush=True)
    sys.stdin.readline()
    os._exit(31)
"""
        with subprocess.Popen([sys.executable, "-c", program, str(self.root), self.serial],
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as worker:
            try:
                run_id = worker.stdout.readline().strip()
                self.assertEqual(read_status(self.root, self.serial)["run_id"], run_id)
                self.assertEqual(read_status(self.root, self.serial)["run_state"], "running")
                with self.assertRaises(TrainingBusy):
                    with StatusSession(self.root.parent / "other", self.serial):
                        self.fail("competing trainer entered")
            finally:
                worker.stdin.write("exit\n")
                worker.stdin.flush()
                worker.wait(timeout=5)
        with StatusSession(self.root.parent / "other", self.serial):
            stale = read_status(self.root, self.serial)
            self.assertEqual(stale["run_state"], "interrupted")
            self.assertFalse(stale["active"])
            self.assertEqual(stale["phase"], "playing")
            self.assertEqual(stale["last_episode"], {"outcome": "TRACK LOST"})
        with StatusSession(self.root, self.serial):
            old = json.loads((Path(stale["run_dir"]) / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(old["run_state"], "interrupted")


if __name__ == "__main__":
    unittest.main()
