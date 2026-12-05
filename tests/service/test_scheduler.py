"""Check SQLite claims, cancellation and per-device scheduling."""

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

from atc_service.config import Settings
from atc_service.store import FileRecord, ResourceError, Row, Store
from atc_service.worker import (
    _assign_submission_work,
    _recover,
    _stop_group,
    run_worker,
)


class SchedulingTest(unittest.TestCase):
    """Exercise the same queue and shutdown paths used by the service."""

    def test_claim_once_and_recover(self) -> None:
        """A concurrent claim creates one attempt which recovery finalizes."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(Path(directory), "test")
            store = Store(settings)
            store.migrate()
            store.issue_token("owner")
            model = FileRecord(uuid4(), "onnx", "model.onnx", 1, "digest")
            store.add_asset("owner", model)
            job = store.submit(
                "owner", "inspect_onnx", model.id, "test", None, True, "key"
            )
            with ThreadPoolExecutor(max_workers=4) as pool:
                claims = list(pool.map(store.claim, ["cpu"] * 4))
            self.assertEqual(sum(item is not None for item in claims), 1)
            _recover(settings, store)
            self.assertEqual(store.job("owner", job["id"])[0]["state"], "failed")

    def test_concurrent_submission_and_cancelled_result(self) -> None:
        """Concurrent retries share one job and cancellation wins over publication."""
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Settings(Path(directory), "test", max_pending_jobs=1))
            store.migrate()
            store.issue_token("owner")
            model = FileRecord(uuid4(), "onnx", "model.onnx", 1, "digest")
            store.add_asset("owner", model)

            def submit(key: str) -> Row:
                """Submit an inspection using an account-scoped idempotency key.

                Parameters
                ----------
                key
                    Client request identifier.

                Returns
                -------
                dict
                    Persistent job record.
                """
                return store.submit("owner", "inspect_onnx", model.id, "test", None, False, key)

            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = list(pool.map(submit, ["same"] * 4))
            self.assertEqual(len({job["id"] for job in jobs}), 1)
            with self.assertRaises(ResourceError) as limit:
                submit("different")
            self.assertEqual(limit.exception.status, 429)
            attempt = store.claim("cpu")
            assert attempt is not None
            store.cancel("owner", attempt["id"])
            self.assertFalse(store.finish(attempt, 0, None, [model]))
            job, outputs = store.job("owner", attempt["id"])
            self.assertEqual((job["state"], outputs), ("cancelled", []))

    @unittest.skipUnless(sys.platform == "linux", "Linux service scheduler")
    def test_inference_waits_for_profile(self) -> None:
        """Keep a waiting inference out of the device lane until profiling exits."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(Path(directory), "test")
            queue = Mock(spec=Store)
            queue.running.return_value = []
            jobs = [{"operation": "profile_om"}, {"operation": "run_npu"}]
            release = Event()
            finished = Event()
            history: list[str] = []

            def claim(lane: str) -> Row | None:
                """Supply two consecutive jobs to the device lane.

                Parameters
                ----------
                lane
                    Requested execution queue.

                Returns
                -------
                dict or None
                    Next device job, if queued.
                """
                if finished.is_set():
                    raise StopIteration
                return jobs.pop(0) if lane == "device" and jobs else None

            def execute(
                config: Settings, store: Store, slot: int, job: Row, device: int | None
            ) -> None:
                """Hold the profiling slot across several scheduler ticks.

                Parameters
                ----------
                config, store, slot, job, device
                    Settings, queue, slot identity, claimed job and optional NPU.
                """
                history.append(job["operation"])
                if job["operation"] == "profile_om":
                    release.wait(5)
                    history.append("profile exited")
                else:
                    finished.set()

            queue.claim.side_effect = claim
            ticks = 0

            def tick(seconds: float) -> None:
                """Release the profiler after several polls.

                Parameters
                ----------
                seconds
                    Requested poll interval.
                """
                nonlocal ticks
                ticks += 1
                self.assertLess(ticks, 500, "Scheduler stopped making progress")
                if ticks >= 3:
                    release.set()
                finished.wait(0.01)

            with (
                patch("atc_service.worker.Store", return_value=queue),
                patch("atc_service.worker._execute", side_effect=execute),
                patch("atc_service.worker.sleep", side_effect=tick),
            ):
                with self.assertRaises(StopIteration):
                    run_worker(settings)
            self.assertEqual(history, ["profile_om", "profile exited", "run_npu"])

    @unittest.skipUnless(sys.platform == "linux", "Linux service scheduler")
    def test_two_cards_share_jobs_and_submissions(self) -> None:
        """Keep a compile and two devices busy, then reuse the first free device."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = Settings(
                root,
                "test",
                ascend_devices=(5, 3),
                compile_slots=1,
                submission_rootfs=root,
                submission_archive=root,
                submission_policy=root,
            )
            queue = Mock(spec=Store)
            queue.running.return_value = []
            jobs = {"device": ["profile"], "compile": ["compile", "waiting"]}
            started = {
                name: Event() for name in ("profile", "compile", "first", "next")
            }
            release = Event()
            release_first = Event()
            assignments: dict[str, tuple[int, int | None]] = {}

            def claim(lane: str) -> Row | None:
                """Return the next ordinary job queued for the requested lane.

                Parameters
                ----------
                lane
                    Scheduler lane being polled.

                Returns
                -------
                Row or None
                    Next job for an available slot.
                """
                return {"name": jobs[lane].pop(0)} if jobs.get(lane) else None

            def execute(
                config: Settings, store: Store, uid: int, job: Row, device: int | None
            ) -> None:
                """Record the assigned card and hold the executor until released.

                Parameters
                ----------
                config, store, uid, job, device
                    Settings, queue, executor identity, claimed job and card.
                """
                name = job["name"]
                assignments[name] = (uid, device)
                started[name].set()
                self.assertTrue((release_first if name == "first" else release).wait(5))

            def tick(seconds: float) -> None:
                """Release the second card while the other slots stay busy.

                Parameters
                ----------
                seconds
                    Requested scheduler poll interval.

                Raises
                ------
                StopIteration
                    The second submission has started on the released card.
                """
                if not release_first.is_set():
                    for name in ("compile", "profile", "first"):
                        self.assertTrue(started[name].wait(2), name)
                    self.assertFalse(started["next"].is_set())
                    release_first.set()
                elif started["next"].wait(0.01):
                    self.assertEqual(jobs["compile"], ["waiting"])
                    release.set()
                    raise StopIteration

            queue.claim.side_effect = claim
            with (
                patch("atc_service.worker.Store", return_value=queue),
                patch("atc_service.submissions.Submissions") as submissions,
                patch(
                    "atc_service.worker._submission_sandbox_ready", return_value=True
                ),
                patch("atc_service.worker._execute", side_effect=execute),
                patch("atc_service.worker._execute_submission", side_effect=execute),
                patch("atc_service.worker.sleep", side_effect=tick),
            ):
                submissions.return_value.claim.side_effect = [
                    {"name": "first"},
                    {"name": "next"},
                ]
                with self.assertRaises(StopIteration):
                    run_worker(settings)
            self.assertEqual(
                assignments,
                {
                    "compile": (20002, None),
                    "profile": (20003, 5),
                    "first": (20004, 3),
                    "next": (20004, 3),
                },
            )

    @unittest.skipUnless(sys.platform == "linux" and os.geteuid() == 0, "needs chown")
    def test_move_submission_checkpoints_to_next_slot(self) -> None:
        """Resume private stage files under the next UID without following links."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            stage = work / "stages" / "intake"
            stage.mkdir(mode=0o700, parents=True)
            program = stage / "program"
            program.write_bytes(b"checkpoint")
            program.chmod(0o700)
            external = root / "external"
            external.mkdir()
            untouched = external / "file"
            untouched.touch()
            (work / "link").symlink_to(external, target_is_directory=True)
            _assign_submission_work(work, 20003)
            _assign_submission_work(work, 20004)
            for path in (work, stage.parent, stage, program):
                self.assertEqual(
                    (path.stat().st_uid, path.stat().st_gid), (20004, 20004)
                )
            self.assertEqual(program.stat().st_mode & 0o777, 0o700)
            self.assertEqual(program.read_bytes(), b"checkpoint")
            self.assertEqual((external.stat().st_uid, untouched.stat().st_uid), (0, 0))

    @unittest.skipUnless(sys.platform == "linux", "POSIX process groups")
    def test_cancel_drains_descendants(self) -> None:
        """A child ignoring TERM must exit before the slot is released."""
        program = (
            "import os,signal,time;"
            "pid=os.fork();"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
            "print('ready',flush=True);time.sleep(60)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", program],
            stdout=subprocess.PIPE,
            start_new_session=True,
        ) as process:
            assert process.stdout is not None
            self.assertEqual(process.stdout.readline(), b"ready\n")
            self.assertEqual(process.stdout.readline(), b"ready\n")
            _stop_group(process)
            with self.assertRaises(ProcessLookupError):
                os.killpg(process.pid, 0)
