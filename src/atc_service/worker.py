"""Schedule debug and submission jobs and supervise their Linux process groups."""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from stat import S_ISREG
from time import monotonic, sleep
from typing import IO, BinaryIO
from uuid import uuid4

from atc_service.config import Settings, runtime_identity
from atc_service.store import FileRecord, ResourceError, Row, Store
from atc_service.workflows import DATASET_EXTENSIONS, planned_stages

LOG = logging.getLogger("atc_service.worker")


def _capture(stream: IO[bytes], path: Path, limit: int) -> None:
    """Save a live log with a bounded prefix and tail.

    Parameters
    ----------
    stream
        Combined stdout and stderr of the task.
    path
        Attempt log path owned by the worker.
    limit
        Maximum number of bytes to retain.
    """
    marker = b"\n[Earlier task output truncated]\n"
    prefix_limit = limit * 3 // 4
    tail_limit = max(0, limit - prefix_limit - len(marker))
    length = 0
    tail = b""
    omitted = False
    with path.open("wb") as output:
        for chunk in iter(lambda: os.read(stream.fileno(), 65536), b""):
            size = min(len(chunk), max(0, prefix_limit - length))
            if size:
                length += output.write(chunk[:size])
                output.flush()
            rest = tail + chunk[size:]
            if len(rest) > tail_limit:
                omitted = True
            tail = rest[-tail_limit:] if tail_limit else b""
        if omitted:
            output.write(marker[: limit - length - len(tail)])
        output.write(tail)


def _publish(settings: Settings, job: Row, output: Path) -> list[FileRecord]:
    """Validate the task manifest and stage registered artifacts.

    Parameters
    ----------
    settings
        Output bounds and persistent storage root.
    job
        Operation and simulation flag.
    output
        Task output directory after container termination.

    Returns
    -------
    list[FileRecord]
        Verified files ready to be registered in SQLite.

    Raises
    ------
    ValueError
        An artifact is invalid, missing, or over the output limit.
    """
    expected = {"inspection.json": "inspection"}
    if job["operation"] == "compile_om":
        name, kind = (
            ("model.simulated", "simulated_om")
            if job["simulated"]
            else ("model.om", "om")
        )
        expected = {name: kind, "build.json": "build_info"}
    manifest = output / "result.json"
    if (
        manifest.is_symlink()
        or not manifest.is_file()
        or manifest.stat().st_size > 8192
    ):
        raise ValueError("Task result manifest is missing or invalid.")
    if json.loads(manifest.read_text(encoding="utf-8")) != {
        "version": 1,
        "artifacts": list(expected),
    }:
        raise ValueError("Task result does not match the expected output files.")
    records = []
    try:
        for filename, kind in expected.items():
            path = output / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError("Task returned a missing or invalid artifact.")
            size = path.stat().st_size
            if (
                size == 0
                or size + sum(record.size for record in records)
                > settings.max_output_bytes
            ):
                raise ValueError("Task output is empty or exceeds the output limit.")
            digest = sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            record = FileRecord(uuid4(), kind, filename, size, digest.hexdigest())
            os.chown(path, os.geteuid(), os.getegid())
            path.chmod(0o600)
            path.replace(settings.data_dir / "assets" / str(record.id))
            records.append(record)
    except (OSError, ValueError):
        for record in records:
            (settings.data_dir / "assets" / str(record.id)).unlink(missing_ok=True)
        raise
    return records


def _open_output(path: Path) -> BinaryIO:
    """Open a regular top-level artifact without following symlinks or FIFOs.

    Parameters
    ----------
    path
        Service-selected filename inside the attempt output directory.

    Returns
    -------
    BinaryIO
        Open descriptor for the checked file.

    Raises
    ------
    ValueError
        The output is not a regular file.
    """
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NOFOLLOW") | getattr(os, "O_NONBLOCK")
    )
    try:
        if not S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Workflow output must be a regular file.")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _sync_workflow(
    settings: Settings,
    store: Store,
    job: Row,
    output: Path,
    stages: dict[str, str],
    published: dict[str, int],
) -> None:
    """Copy each allowed artifact as soon as its stage durably succeeds.

    Parameters
    ----------
    settings
        Output bounds and persistent storage root.
    store
        Job and asset database.
    job
        Active workflow attempt.
    output
        Per-attempt output directory.
    stages
        Previously stored stage states, updated in place.
    published
        Bytes already registered per filename, updated in place.
    """
    for attempt in range(3):
        try:
            with _open_output(output / "progress.json") as stream:
                data = stream.read(4097)
            break
        except FileNotFoundError:
            return
        except OSError as error:
            if error.errno != getattr(errno, "ENODATA", None) or attempt == 2:
                raise
            # A Docker Desktop bind mount can invalidate an open handle on replace.
            sleep(0.01)
    if len(data) > 4096:
        raise ValueError("Workflow progress snapshot is too large.")
    snapshot = json.loads(data)
    state = snapshot.get("stages", snapshot) if isinstance(snapshot, dict) else snapshot
    allowed = set(planned_stages(job["workflow"]))
    if not isinstance(state, dict) or any(
        stage not in allowed
        or status not in ("running", "succeeded", "failed", "skipped")
        for stage, status in state.items()
    ):
        raise ValueError("Invalid workflow progress snapshot.")
    times = dict(job["stage_times"])
    for stage, entries in snapshot.get("times", {}).items():
        if stage not in allowed or not isinstance(entries, dict):
            raise ValueError("Invalid workflow stage timing.")
        for field, stamp in entries.items():
            if (
                field not in {"started_at", "finished_at"}
                or not isinstance(stamp, str)
                or datetime.fromisoformat(stamp).tzinfo is None
            ):
                raise ValueError("Invalid workflow stage timestamp.")
        times[stage] = entries
    for stage, status in stages.items():
        if status in {"succeeded", "failed", "skipped"}:
            state[stage] = status
    if state == stages:
        return

    name, kind = (
        ("model.simulated", "simulated_om") if job["simulated"] else ("model.om", "om")
    )
    bundles = {
        "compile": {name: kind, "build.json": "build_info"},
        "compile_baseline": {"baseline.om": "baseline_om"},
        "compare": {"accuracy.json": "accuracy"},
        "profile": {"profiling.zip": "profiling"},
        "infer": {"tensors.zip": "tensors"},
    }
    if job["operation"] == "quantize_onnx":
        bundles["quantize"] = {"model.quantized.onnx": "quantized_onnx"}
    if (
        not job["simulated"]
        and job["workflow"]["precision"] == "int8"
        and job["operation"] in {"compile_om", "retry_step"}
    ):
        bundles["compare"].update(
            {
                "accuracy-onnx-vs-int8.json": "accuracy",
                "accuracy-fp-vs-int8.json": "accuracy",
            }
        )
    awaiting = [
        stage
        for stage in bundles
        if state.get(stage) == "succeeded" and stages.get(stage) != "succeeded"
    ]
    for stage in awaiting:
        state[stage] = "running"
    for stage in awaiting:
        state[stage] = "succeeded"
        try:
            files = _publish_bundle(
                settings,
                store,
                job,
                output,
                state,
                bundles[stage],
                settings.max_output_bytes - sum(published.values()),
                times,
            )
        except (OSError, ValueError) as error:
            if (
                stage in {"compile", "quantize", "infer"}
                or job["operation"] != "compile_om"
            ):
                raise
            state[stage] = "failed"
            LOG.warning(
                "job_id=%s stage=%s event=output_not_published error=%s",
                job["id"],
                stage,
                error,
            )
        else:
            stages.update(state)
            published.update({record.filename: record.size for record in files})
    if state != stages:
        store.publish_progress(job, state, [], times=times)
        stages.update(state)
    job["stage_times"] = times


def _publish_bundle(
    settings: Settings,
    store: Store,
    job: Row,
    output: Path,
    state: dict[str, str],
    bundle: dict[str, str],
    remaining: int,
    times: Row,
) -> list[FileRecord]:
    """Copy and register all artifacts belonging to one completed stage.

    Parameters
    ----------
    settings
        Service asset storage path.
    store
        Database used to register the artifact bundle.
    job
        Active workflow attempt.
    output
        Executor's isolated output directory.
    state
        Current stage states conditional on publication.
    bundle
        Allowlisted filenames and asset kinds belonging to the stage.
    remaining
        Total artifact byte budget left for the job.
    times
        Timestamp metadata for the current workflow phases.

    Returns
    -------
    list[FileRecord]
        Newly published artifacts.
    """
    records = []
    paths = []
    try:
        for name, kind in bundle.items():
            identifier = uuid4()
            destination = settings.data_dir / "assets" / str(identifier)
            paths.append(destination)
            size = 0
            digest = sha256()
            with (
                _open_output(output / name) as source,
                destination.open("xb") as target,
            ):
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > remaining:
                        raise ValueError("Workflow artifacts exceed the output limit.")
                    digest.update(chunk)
                    target.write(chunk)
            if size == 0:
                raise ValueError("Workflow returned an empty artifact.")
            records.append(FileRecord(identifier, kind, name, size, digest.hexdigest()))
            remaining -= size
        summary = None
        if "accuracy.json" in bundle:
            with _open_output(output / "accuracy-summary.json") as stream:
                data = stream.read(4097)
            if len(data) > 4096:
                raise ValueError("Accuracy summary exceeds the metadata limit.")
            summary = json.loads(data)
            if not isinstance(summary, dict):
                raise ValueError("Invalid accuracy summary.")
        store.publish_progress(job, state, records, summary, times)
    except (OSError, ValueError):
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    return records


def _recover(settings: Settings, store: Store) -> None:
    """Finalize interrupted attempts after the container PID namespace restarts.

    Parameters
    ----------
    settings, store
        Persistent attempt directories and database.
    """
    for job in store.running():
        attempt = job["attempt_id"]
        directory = settings.data_dir / "runs" / str(attempt)
        store.finish(
            job, None, "Worker was interrupted. Submit the operation again.", []
        )
        shutil.rmtree(directory / "input", ignore_errors=True)
        shutil.rmtree(directory / "output", ignore_errors=True)
        LOG.warning("job_id=%s attempt_id=%s event=recovered", job["id"], attempt)


def _executor_identity(
    settings: Settings, store: Store, job: Row, previous_om: str | None
) -> str:
    """Record the installed runtime and verify the provenance of resumed work.

    Parameters
    ----------
    settings, store, job, previous_om
        Asset storage, database, active attempt and optional previously built OM.

    Returns
    -------
    str
        Base image and installed tool version.

    Raises
    ------
    ResourceError
        A retry would mix tools from different releases.
    """
    image_id = runtime_identity()
    if previous_om is not None:
        build_id = store.build_info_for_om(job, previous_om)
        recorded = None
        if build_id is not None:
            try:
                with (settings.data_dir / "assets" / str(build_id)).open(
                    "rb"
                ) as stream:
                    data = stream.read(65537)
                if len(data) <= 65536:
                    manifest = json.loads(data)
                    if isinstance(manifest, dict):
                        recorded = manifest.get("executor_image")
            except (OSError, ValueError, RecursionError):
                pass
        if recorded != image_id:
            raise ResourceError(
                409,
                "The installed tools differ from the original build. Recompile the model or restore its tool version.",
            )
    store.pin_executor(job, image_id)
    return image_id


def _stop_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate and drain the entire job process group before reusing its slot.

    Parameters
    ----------
    process
        Leader started in a new session. Container init reaps orphan children.
    """
    deadline = monotonic() + 2
    try:
        os.killpg(process.pid, signal.SIGTERM)
        while True:
            process.poll()
            os.killpg(process.pid, 0)
            if monotonic() >= deadline:
                os.killpg(process.pid, signal.SIGKILL)
            sleep(0.05)
    except ProcessLookupError:
        process.wait()


def _execute(
    settings: Settings,
    store: Store,
    executor_uid: int,
    job: Row,
    physical_device: int | None,
) -> None:
    """Stage one operation, execute it, and publish verified results.

    Parameters
    ----------
    settings
        Task resource limits and storage paths.
    store
        Persistent job state and cancellation requests.
    executor_uid
        Linux identity selected for the task subprocess.
    job
        Claimed job and execution attempt.
    physical_device
        Host NPU ID assigned to this slot, if any.
    """
    attempt = job["attempt_id"]
    directory = settings.data_dir / "runs" / str(attempt)
    inputs = directory / "input"
    output = directory / "output"
    error = None
    records: list[FileRecord] = []
    exit_code = None
    stages: dict[str, str] = dict(job["stages"])
    published: dict[str, int] = {}
    deferred = False
    LOG.info("job_id=%s attempt_id=%s event=started", job["id"], attempt)
    try:
        directory.mkdir(mode=0o700, parents=True)
        inputs.mkdir()
        output.mkdir()
        os.chown(directory, -1, executor_uid)
        directory.chmod(0o710)
        os.chown(output, executor_uid, executor_uid)
        output.chmod(0o700)
        workflow = job["workflow"]
        action = workflow.get("action") if workflow is not None else None
        checks = workflow is not None and (
            workflow["compare"] or workflow["profile"] or action == "retry_step"
        )
        split = bool(checks and action in {None, "retry_step"})
        phase = (
            "verify"
            if split and job["lane"] == "device"
            else "build"
            if split
            else "all"
        )
        deferred = phase == "build"
        asset_dir = settings.data_dir / "assets"
        shutil.copyfile(
            asset_dir / str(job["input_id"]),
            inputs / ("reference.zip" if action == "compare_outputs" else "model.onnx"),
        )
        primary = None
        callback_sandbox = None
        if workflow is not None:
            workflow = {
                **workflow,
                "calibration": workflow["calibration"][
                    : settings.max_calibration_samples
                ],
            }
            if cpp := workflow.get("cpp"):
                if not settings.cpp_processing_enabled or executor_uid == 0:
                    raise ValueError("The debug C++ sandbox is unavailable.")
                shutil.copyfile(asset_dir / cpp["source_id"], inputs / "algorithm.cpp")
                callback_sandbox = {
                    "root": str(settings.submission_rootfs),
                    "timeout": min(120, settings.timeout_seconds),
                }
            _, own_outputs = store.job(job["owner"], job["id"])
            published.update(
                {record["filename"]: record["size"] for record in own_outputs}
            )
            sources_by_kind = {
                record["kind"]: str(record["id"]) for record in own_outputs
            }
            primary = workflow.get("primary_id") or (
                sources_by_kind.get("om") or sources_by_kind.get("simulated_om")
                if phase == "verify"
                else None
            )
            baseline = workflow.get("baseline_id") or sources_by_kind.get("baseline_om")
            if (
                phase == "verify" or action in {"run_npu", "profile_om"}
            ) and not primary:
                raise ValueError("The required finished OM is unavailable.")
            for filename, identifier in (
                ("primary.om", primary),
                ("baseline.om", baseline),
                ("actual.zip", workflow.get("actual_id")),
            ):
                if identifier:
                    shutil.copyfile(asset_dir / identifier, inputs / filename)
            sources = store.dataset_sources({**job, "workflow": workflow})
            if sources:
                dataset = inputs / "dataset"
                dataset.mkdir()
                for asset_id, source_name in sources.items():
                    suffix = Path(source_name).suffix.lower()
                    if suffix not in DATASET_EXTENSIONS:
                        raise ValueError("Invalid dataset file type.")
                    shutil.copyfile(
                        settings.data_dir / "assets" / asset_id,
                        dataset / (asset_id + suffix),
                    )
        use_npu = job["lane"] == "device" and not job["simulated"]
        if use_npu and physical_device is None:
            raise ValueError("The 910B2 runtime device is unavailable.")
        image_id = _executor_identity(
            settings,
            store,
            job,
            primary if phase == "verify" or action == "retry_step" else None,
        )
        (inputs / "request.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "operation": job["operation"],
                    "preset": job["preset"],
                    "simulated": job["simulated"],
                    "workflow": workflow,
                    "physical_device": physical_device if use_npu else None,
                    "phase": phase,
                    "executor_image": image_id,
                    "limit_bytes": settings.max_output_bytes,
                    "callback_sandbox": callback_sandbox,
                }
            ),
            encoding="utf-8",
        )
        for path in (inputs, *inputs.rglob("*")):
            os.chown(path, -1, executor_uid)
            path.chmod(0o550 if path.is_dir() else 0o440)
        device_groups = (
            sorted(
                {
                    path.stat().st_gid
                    for path in (
                        *Path("/dev").glob("davinci*"),
                        Path("/dev/devmm_svm"),
                        Path("/dev/hisi_hdc"),
                    )
                    if path.exists() and path.stat().st_gid != 0
                }
            )
            if use_npu
            else []
        )
        command = [
            "setpriv",
            f"--reuid={executor_uid}",
            f"--regid={executor_uid}",
            "--groups=" + ",".join(map(str, device_groups))
            if device_groups
            else "--clear-groups",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "--no-new-privs",
            "--",
            "prlimit",
            f"--fsize={settings.max_output_bytes}",
            "--",
            sys.executable,
            "-I",
            "-u",
            "-m",
            "atc_tools.executor",
        ]
        executor_user = "root" if executor_uid == 0 else f"atc-slot-{executor_uid}"
        environment = {
            **os.environ,
            "HOME": str(output),
            "USER": executor_user,
            "LOGNAME": executor_user,
            "ASCEND_PROCESS_LOG_PATH": str(output / "vendor-logs"),
            "TMPDIR": str(output),
            "ATC_TASK_INPUT": str(inputs),
            "ATC_TASK_OUTPUT": str(output),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TE_PARALLEL_COMPILER": "2",
            "OPENCV_IO_MAX_IMAGE_PIXELS": "16777216",
        }
        process = subprocess.Popen(
            command,
            cwd=output,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = monotonic() + settings.timeout_seconds
        log_path = directory / "task.log"
        assert process.stdout is not None
        with process.stdout, ThreadPoolExecutor(max_workers=1) as collector:
            capture = collector.submit(
                _capture, process.stdout, log_path, settings.max_log_bytes
            )
            try:
                while True:
                    exit_code = process.poll()
                    total = 0
                    scratch = 0
                    for path in output.rglob("*"):
                        try:
                            info = path.lstat()
                        except FileNotFoundError:
                            continue
                        if S_ISREG(info.st_mode):
                            if path.parent == output:
                                total += info.st_size
                            else:
                                scratch += info.st_size
                    if (
                        total > settings.max_output_bytes + 8192
                        or scratch > settings.scratch_bytes
                    ):
                        raise ResourceError(
                            413, "Execution exceeded the output or scratch space limit."
                        )
                    if workflow is not None:
                        _sync_workflow(settings, store, job, output, stages, published)
                    if exit_code is not None:
                        break
                    if store.cancel_requested(job["id"]):
                        error = "Execution cancelled."
                        break
                    if monotonic() >= deadline:
                        error = "Execution exceeded the time limit."
                        break
                    sleep(0.25)
            finally:
                _stop_group(process)
            capture.result()
        if error is None:
            if exit_code == 0:
                if workflow is None:
                    records = _publish(settings, job, output)
                else:
                    expected = planned_stages(workflow)
                    if deferred:
                        expected = expected[: expected.index("prepare_validation")]
                    if any(
                        stages.get(stage) not in {"succeeded", "failed", "skipped"}
                        for stage in expected
                    ):
                        raise ValueError(
                            "Workflow exited without a complete stage result."
                        )
                    if any(
                        stages.get(stage) != "succeeded"
                        for stage in {"compile", "infer", "quantize"} & set(expected)
                    ):
                        raise ValueError("A required workflow stage failed.")
                    if (
                        action == "retry_step"
                        and not deferred
                        and stages.get(workflow["retry_step"]) != "succeeded"
                    ):
                        raise ValueError("The retried verification step failed.")
            else:
                error = f"Execution exited with status {exit_code}. See the task log."
    except ResourceError as failure:
        error = str(failure)
    except (OSError, ValueError):
        LOG.exception(
            "job_id=%s attempt_id=%s event=execution_error", job["id"], attempt
        )
        error = "Execution or result collection failed. See the task log or contact an operator."
    # Remove phase-local inputs before releasing its slot or queueing verification.
    shutil.rmtree(inputs, ignore_errors=True)
    shutil.rmtree(output, ignore_errors=True)
    rejected = None
    try:
        accepted = (
            deferred and error is None and store.queue_verification(job)
        ) or store.finish(job, exit_code, error, records)
    except ResourceError as failure:
        accepted = False
        rejected = str(failure)
    if not accepted:
        for record in records:
            (settings.data_dir / "assets" / str(record.id)).unlink(missing_ok=True)
    if rejected is not None:
        store.finish(job, exit_code, rejected, [])
    LOG.info(
        "job_id=%s attempt_id=%s event=finished exit_code=%s",
        job["id"],
        attempt,
        exit_code,
    )


def _assign_submission_work(output: Path, executor_uid: int) -> None:
    """Grant the assigned slot access to the submission's private checkpoints.

    Parameters
    ----------
    output
        Service-created work directory for this revision.
    executor_uid
        UID and GID of the executor that will resume the submission.

    Raises
    ------
    ValueError
        Transferring a checkpoint would also change a hard-linked file.
    """
    for path in output.rglob("*"):
        info = path.lstat()
        if info.st_uid == executor_uid and info.st_gid == executor_uid:
            continue
        if S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise ValueError("Cannot transfer a hard-linked submission checkpoint.")
        os.chown(path, executor_uid, executor_uid, follow_symlinks=False)
    os.chown(output, executor_uid, executor_uid)


def _execute_submission(
    settings: Settings,
    store: Store,
    executor_uid: int,
    row: Row,
    physical_device: int | None,
) -> None:
    """Run a submission on its assigned device and publish a verified archive.

    Parameters
    ----------
    settings, store
        Deployment settings and persistent submission state.
    executor_uid, row
        Linux executor identity and claimed submission.
    physical_device
        Assigned host NPU ID, or None for a device-free simulation.
    """
    from atc_service.submissions import (
        Submissions,
        publish_archive,
        submission_files,
        submission_sdk_digest,
    )

    submissions = Submissions(store)
    directory = settings.data_dir / "runs" / f"submission-{row['id']}"
    inputs, output = directory / "input", directory / "work"
    stages = dict(row["stages"])
    agreement = None
    try:
        if row["request"]["image"] != settings.runtime or row["request"].get(
            "aip_revision", ""
        ) != os.getenv("ATC_SUBMISSION_AIP_REVISION", ""):
            raise ValueError("The submission toolchain changed. Submit a new revision.")
        if "aip_sdk_sha256" in row["request"] and row["request"][
            "aip_sdk_sha256"
        ] != submission_sdk_digest(settings):
            raise ValueError("The submission AIP SDK changed. Submit a new revision.")
        directory.mkdir(mode=0o710, exist_ok=True)
        os.chown(directory, -1, executor_uid)
        directory.chmod(0o710)
        for folder in (inputs, output):
            folder.mkdir(mode=0o700, exist_ok=True)
        os.chown(inputs, -1, executor_uid)
        inputs.chmod(0o750)
        _assign_submission_work(output, executor_uid)
        for name, asset in submission_files(settings, row["request"]).items():
            path = inputs / name
            if not path.exists():
                temporary = path.with_suffix(".incoming")
                shutil.copyfile(asset, temporary)
                temporary.replace(path)
            os.chown(path, -1, executor_uid)
            path.chmod(0o440)
        request = inputs / "request.json"
        request.unlink(missing_ok=True)
        request.write_text(
            json.dumps(
                {
                    **row["request"],
                    "operation": "submission",
                    "version": 1,
                    "device": physical_device,
                    "sandbox_root": str(settings.submission_rootfs),
                    "sandbox_timeout": min(120, settings.timeout_seconds),
                    "limit_bytes": settings.max_output_bytes,
                    "scratch_bytes": settings.scratch_bytes,
                    "max_calibration_samples": settings.max_calibration_samples,
                }
            ),
            encoding="utf-8",
        )
        os.chown(request, -1, executor_uid)
        request.chmod(0o440)
        groups = sorted(
            {
                path.stat().st_gid
                for path in (
                    *Path("/dev").glob("davinci*"),
                    Path("/dev/devmm_svm"),
                    Path("/dev/hisi_hdc"),
                )
                if not row["request"]["simulated"]
                and path.exists()
                and path.stat().st_gid != 0
            }
        )
        process = subprocess.Popen(
            [
                "setpriv",
                f"--reuid={executor_uid}",
                f"--regid={executor_uid}",
                "--groups=" + ",".join(map(str, groups))
                if groups
                else "--clear-groups",
                "--inh-caps=-all",
                "--ambient-caps=-all",
                "--no-new-privs",
                "--",
                "prlimit",
                f"--fsize={settings.max_output_bytes}",
                "--",
                sys.executable,
                "-I",
                "-u",
                "-m",
                "atc_tools.executor",
            ],
            cwd=output,
            env={
                **os.environ,
                "ATC_TASK_INPUT": str(inputs),
                "ATC_TASK_OUTPUT": str(output),
                "HOME": str(output),
                "TMPDIR": str(output),
                "ASCEND_PROCESS_LOG_PATH": str(output / "vendor-logs"),
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TE_PARALLEL_COMPILER": "2",
                "OPENCV_IO_MAX_IMAGE_PIXELS": "16777216",
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        log_path = directory / "submission.log"
        deadline = monotonic() + settings.timeout_seconds
        progress = output / "progress.json"
        with process.stdout, ThreadPoolExecutor(max_workers=1) as collector:
            capture = collector.submit(
                _capture, process.stdout, log_path, settings.max_log_bytes
            )
            try:
                while True:
                    try:
                        latest = json.loads(progress.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        latest = stages
                    snapshot = {**stages, **latest}
                    if snapshot != stages:
                        stages = snapshot
                        submissions.progress(row["id"], stages)
                    total = 0
                    for path in output.rglob("*"):
                        try:
                            info = path.lstat()
                        except FileNotFoundError:
                            continue
                        if S_ISREG(info.st_mode):
                            total += info.st_size
                    if total > settings.scratch_bytes:
                        raise ValueError("Submission exceeded the scratch space limit.")
                    if process.poll() is not None:
                        break
                    if monotonic() >= deadline:
                        raise ValueError("Submission exceeded the time limit.")
                    sleep(0.25)
            finally:
                _stop_group(process)
            capture.result()
        if process.returncode != 0:
            raise ValueError(
                f"Execution exited with status {process.returncode}. See the submission log."
            )
        agreement = json.loads(
            (output / "stages/compare/agreement.json").read_text(encoding="utf-8")
        )
        if not agreement["passed"]:
            stages["profile"] = {"state": "skipped"}
            stages["archive"] = {"state": "skipped"}
            submissions.progress(row["id"], stages, "rejected", agreement=agreement)
        elif row["request"]["simulated"]:
            stages["archive"] = {"state": "skipped"}
            submissions.progress(row["id"], stages, "verified", agreement=agreement)
        else:
            now = datetime.now(timezone.utc).isoformat()
            stages["archive"] = {"state": "running", "started_at": now}
            submissions.progress(row["id"], stages, agreement=agreement)
            publish_archive(settings, submissions.archive_path(row), row, output)
            stages["archive"].update(
                state="succeeded", finished_at=datetime.now(timezone.utc).isoformat()
            )
            submissions.progress(row["id"], stages, "archived", agreement=agreement)
    except (OSError, ValueError, RuntimeError) as error:
        LOG.warning(
            "submission_id=%s event=submission_failed error=%s", row["id"], error
        )
        if not stages:
            stages["intake"] = {"state": "failed"}
        for stage in stages.values():
            if stage["state"] == "running":
                stage.update(
                    state="failed", finished_at=datetime.now(timezone.utc).isoformat()
                )
        submissions.progress(
            row["id"], stages, "failed", agreement=agreement, error=str(error)
        )
    else:
        shutil.rmtree(inputs, ignore_errors=True)
        shutil.rmtree(output, ignore_errors=True)


def _executor_checks(settings: Settings) -> Row:
    """Check installed executables and the configured devices.

    Parameters
    ----------
    settings
        Enabled toolchain configuration.

    Returns
    -------
    dict
        Scheduler health checks published to the API.
    """
    checks = {"executor": find_spec("atc_tools") is not None}
    if not settings.simulate_compile:
        checks["atc"] = shutil.which("atc") is not None
        if settings.amct_targets:
            checks["amct"] = shutil.which("amct_onnx") is not None
        if settings.ascend_devices:
            checks["device"] = all(
                Path(f"/dev/davinci{device}").exists()
                for device in settings.ascend_devices
            )
            checks["msprof"] = shutil.which("msprof") is not None
    return checks


def _submission_sandbox_ready(settings: Settings, executor_uid: int) -> bool:
    """Probe the sandbox under the same nonroot UID used for submissions."""
    try:
        subprocess.run(
            [
                "setpriv",
                f"--reuid={executor_uid}",
                f"--regid={executor_uid}",
                "--clear-groups",
                "--inh-caps=-all",
                "--ambient-caps=-all",
                "--no-new-privs",
                "--",
                sys.executable,
                "-I",
                "-c",
                "import sys; from pathlib import Path; "
                "from atc_tools.submission_sandbox import Sandbox; "
                "Sandbox(Path(sys.argv[1]), 10, 1048576).probe()",
                str(settings.submission_rootfs),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        details = (
            error.stderr if isinstance(error, subprocess.CalledProcessError) else None
        )
        LOG.error("event=submission_sandbox_unavailable error=%s", details or error)
        return False
    return True


def run_worker(settings: Settings) -> None:
    """Run one scheduler with an exclusive slot for each configured NPU.

    Parameters
    ----------
    settings
        Storage, concurrency and execution settings.
    """
    import fcntl

    store = Store(settings)
    with (settings.data_dir / "scheduler.lock").open("a") as lease:
        from atc_service.submissions import Submissions

        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _recover(settings, store)
        submissions = Submissions(store) if settings.submission_rootfs else None
        if submissions is not None:
            submissions.recover()
        slots = settings.execution_slots
        submission_enabled = submissions is not None and submissions.available()
        sandbox_configured = submission_enabled or settings.cpp_processing_enabled
        sandbox_ready = sandbox_configured and all(
            _submission_sandbox_ready(settings, 20000 + slot)
            for slot, (lane, _) in enumerate(slots)
            if lane == "device"
        )
        submission_ready = submission_enabled and sandbox_ready
        running: dict[int, Future[None]] = {}
        due = monotonic()
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            while True:
                if monotonic() >= due:
                    checks = _executor_checks(settings)
                    if sandbox_configured:
                        checks["submission_sandbox"] = sandbox_ready
                    store.record_worker_status(checks)
                    store.clear_browser_files()
                    due = monotonic() + 5
                for slot, (lane, physical_device) in enumerate(slots):
                    task = running.get(slot)
                    if task is not None:
                        if not task.done():
                            continue
                        task.result()
                        del running[slot]
                    job = store.claim(lane)
                    if job is not None:
                        executor_uid = 0 if settings.run_as_root else 20000 + slot
                        running[slot] = pool.submit(
                            _execute,
                            settings,
                            store,
                            executor_uid,
                            job,
                            physical_device,
                        )
                    elif (
                        lane == "device"
                        and submission_ready
                        and submissions is not None
                    ):
                        submission = submissions.claim()
                        if submission is not None:
                            running[slot] = pool.submit(
                                _execute_submission,
                                settings,
                                store,
                                20000 + slot,
                                submission,
                                physical_device,
                            )
                sleep(0.25)
