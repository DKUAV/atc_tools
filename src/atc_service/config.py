"""Settings shared by the HTTP service and its worker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from atc_tools import DEFAULT_MAX_CALIBRATION_SAMPLES


@dataclass(frozen=True)
class Settings:
    """Store immutable deployment settings for the service."""

    data_dir: Path
    runtime: str
    simulate_compile: bool = False
    max_upload_bytes: int = 512 * 1024 * 1024
    max_log_bytes: int = 4 * 1024 * 1024
    max_output_bytes: int = 1024 * 1024 * 1024
    timeout_seconds: int = 900
    max_pending_jobs: int = 8
    max_account_bytes: int = 4 * 1024 * 1024 * 1024
    browser_secure_cookies: bool = True
    browser_session_seconds: int = 12 * 60 * 60
    amct_targets: tuple[str, ...] = ()
    ascend_devices: tuple[int, ...] = ()
    cpu_slots: int = 2
    compile_slots: int = 1
    scratch_bytes: int = 4 * 1024**3
    run_as_root: bool = False
    submission_rootfs: Path | None = None
    submission_policy: Path | None = None
    submission_archive: Path | None = None
    submission_collectors: tuple[str, ...] = ()
    max_calibration_samples: int = DEFAULT_MAX_CALIBRATION_SAMPLES

    @classmethod
    def from_env(cls) -> Settings:
        """Read configuration supplied by the deployment.

        Returns
        -------
        Settings
            Service, storage, and task limits.

        Raises
        ------
        ValueError
            An environment setting is invalid.
        """
        visible = os.environ.get("ASCEND_VISIBLE_DEVICES", "").strip()
        devices = [item.strip() for item in visible.split(",")] if visible else []
        if any(not (item.isascii() and item.isdecimal()) for item in devices):
            raise ValueError(
                "ASCEND_VISIBLE_DEVICES must be empty or a comma-separated list "
                "of physical NPU IDs."
            )
        return cls(
            data_dir=Path(os.environ.get("ATC_DATA_DIR", "/data")),
            runtime=runtime_identity(),
            simulate_compile=os.environ.get("ATC_SIMULATE_COMPILE") == "1",
            max_upload_bytes=int(
                os.environ.get("ATC_MAX_UPLOAD_BYTES", 512 * 1024 * 1024)
            ),
            max_log_bytes=int(os.environ.get("ATC_MAX_LOG_BYTES", 4 * 1024 * 1024)),
            max_output_bytes=int(
                os.environ.get("ATC_MAX_OUTPUT_BYTES", 1024 * 1024 * 1024)
            ),
            timeout_seconds=int(os.environ.get("ATC_TIMEOUT_SECONDS", 900)),
            max_pending_jobs=int(os.environ.get("ATC_MAX_PENDING_JOBS", 8)),
            max_account_bytes=int(
                os.environ.get("ATC_MAX_ACCOUNT_BYTES", 4 * 1024 * 1024 * 1024)
            ),
            browser_secure_cookies=os.environ.get("ATC_BROWSER_SECURE_COOKIES") != "0",
            browser_session_seconds=int(
                os.environ.get("ATC_BROWSER_SESSION_SECONDS", 43200)
            ),
            amct_targets=tuple(
                filter(None, os.environ.get("ATC_AMCT_TARGETS", "").split(","))
            ),
            ascend_devices=tuple(map(int, devices)),
            cpu_slots=int(os.environ.get("ATC_CPU_SLOTS", 2)),
            compile_slots=int(os.environ.get("ATC_COMPILE_SLOTS", 1)),
            max_calibration_samples=int(
                os.environ.get(
                    "ATC_MAX_CALIBRATION_SAMPLES", DEFAULT_MAX_CALIBRATION_SAMPLES
                )
            ),
            scratch_bytes=int(os.environ.get("ATC_SCRATCH_BYTES", 4 * 1024**3)),
            run_as_root=os.environ.get("ATC_RUN_AS_ROOT") == "1",
            submission_rootfs=_optional_path("ATC_SUBMISSION_ROOTFS"),
            submission_policy=_optional_path("ATC_SUBMISSION_POLICY"),
            submission_archive=_optional_path("ATC_SUBMISSION_ARCHIVE"),
            submission_collectors=tuple(
                name.strip()
                for name in os.environ.get("ATC_SUBMISSION_COLLECTORS", "").split(",")
                if name.strip()
            ),
        )

    def __post_init__(self) -> None:
        """Validate execution limits and configured target devices.

        Raises
        ------
        ValueError
            A resource limit or device configuration is invalid.
        """
        if not set(self.amct_targets) <= {"310B4", "910B2"}:
            raise ValueError("ATC_AMCT_TARGETS may contain 310B4 and 910B2.")
        if any(device < 0 for device in self.ascend_devices):
            raise ValueError("The physical NPU device ID must be nonnegative.")
        if len(set(self.ascend_devices)) != len(self.ascend_devices):
            raise ValueError(
                "ASCEND_VISIBLE_DEVICES must contain distinct physical NPU IDs."
            )
        if self.max_calibration_samples < 1:
            raise ValueError("ATC_MAX_CALIBRATION_SAMPLES must be a positive integer.")
        submission_paths = (
            self.submission_rootfs,
            self.submission_policy,
            self.submission_archive,
        )
        if any(submission_paths) and (
            not all(submission_paths)
            or any(not path.is_absolute() for path in submission_paths if path)
        ):
            raise ValueError("Configure all three submission paths as absolute paths.")
        if (
            min(
                self.max_upload_bytes,
                self.max_log_bytes,
                self.max_output_bytes,
                self.timeout_seconds,
                self.max_pending_jobs,
                self.max_account_bytes,
                self.browser_session_seconds,
                self.cpu_slots,
                self.compile_slots,
                self.scratch_bytes,
            )
            <= 0
        ):
            raise ValueError("The service resource limits must be positive.")

    @property
    def execution_slots(self) -> list[tuple[str, int | None]]:
        """Build the scheduler slots in Linux executor UID order.

        Returns
        -------
        list of tuple
            Lane and optional physical NPU ID for each slot. An unassigned
            device slot lets simulated jobs run on hosts without an NPU.
        """
        return (
            [("cpu", None)] * self.cpu_slots
            + [("compile", None)] * self.compile_slots
            + [("device", device) for device in self.ascend_devices or (None,)]
        )

    @property
    def cpp_processing_enabled(self) -> bool:
        """Return whether debug callbacks can run with the configured nonroot sandbox."""
        return self.submission_rootfs is not None and not self.run_as_root

    def compile_preset(self) -> dict[str, str | bool]:
        """Return the enabled 310B4 preset.

        Returns
        -------
        dict[str, str | bool]
            The public preset for the installed compiler or the simulator.
        """
        if self.simulate_compile:
            return {"id": "310b4-simulation", "target": "310B4", "simulated": True}
        return {"id": "310b4-float", "target": "310B4", "simulated": False}


def _optional_path(name: str) -> Path | None:
    """Read an optional absolute deployment path from the environment."""
    value = os.environ.get(name)
    return Path(value) if value else None


def runtime_identity() -> str:
    """Identify the currently installed tools and the base toolchain.

    Returns
    -------
    str
        Build identity including local wheel updates.
    """
    return (
        f"{os.environ.get('ATC_BASE_IMAGE', 'local')}/atc_tools-{version('atc_tools')}"
    )
