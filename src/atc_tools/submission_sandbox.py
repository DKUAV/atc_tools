"""Compile and invoke submitted C++ through an isolated runner."""

from __future__ import annotations

import shutil
import struct
import subprocess
from collections.abc import Mapping
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    c_char_p,
    c_int,
    c_uint,
    c_uint32,
    c_uint64,
    c_void_p,
    pointer,
)
from dataclasses import dataclass
from errno import ENOSYS, EPERM
from math import isfinite, prod
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO

import numpy as np

from atc_tools.model.tensor_io import Array, Tensor
from atc_tools.submission_data import (
    Expected,
    Mask,
    Result,
    Task,
    decode_mask,
    decode_result,
)

_DTYPES = (
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
    "float16",
    "float32",
    "float64",
    "bool",
)
_MAX_TENSOR = 128 * 1024**2
_MAX_CONTEXT = 64
_TASKS: tuple[Task, ...] = (
    "classification",
    "detection",
    "semantic_segmentation",
    "instance_segmentation",
)
_SDK = Path(__file__).parent
_INCLUDE = (
    _SDK if (_SDK / "atc_submission_v1.h").is_file() else _SDK.parents[1] / "include"
)


@dataclass(frozen=True)
class PreparedInputs:
    """Prepared V2 inputs reusable across backends.

    Attributes
    ----------
    tensors
        Validated host arrays by original model input name.
    context
        Finite per-sample values returned by the preprocessing callback.
    """

    tensors: dict[str, Array]
    context: tuple[float, ...]


def _read_context(source: BinaryIO) -> tuple[float, ...]:
    """Read the bounded parameters from a V2 preprocessing response.

    Parameters
    ----------
    source
        Runner response positioned at the count-prefixed context.

    Returns
    -------
    tuple[float, ...]
        Finite parameters in callback order.

    Raises
    ------
    ValueError
        The context is truncated, exceeds its size limit, or is nonfinite.
    """
    count = _u32(source)
    if count > _MAX_CONTEXT:
        raise ValueError("Too many preprocessing context values.")
    context = struct.unpack(f"<{count}d", _read(source, 8 * count))
    if not all(map(isfinite, context)):
        raise ValueError("Preprocessing context must contain finite values.")
    return context


def _read(source: BinaryIO, count: int) -> bytes:
    """Read exactly the validated number of protocol bytes."""
    data = source.read(count)
    if len(data) != count:
        raise ValueError("Incomplete sandbox response.")
    return data


def _u32(source: BinaryIO) -> int:
    """Read a little-endian unsigned integer from the response."""
    return int.from_bytes(_read(source, 4), "little")


def _spec(spec: Tensor) -> bytes:
    """Encode a concrete tensor name, shape, and dtype."""
    name = spec.name.encode()
    if not 0 < len(name) <= 4096 or len(spec.shape) > 32:
        raise ValueError("Unsupported tensor name or rank.")
    return (
        struct.pack("<I", len(name))
        + name
        + struct.pack("<I", len(spec.shape))
        + struct.pack(f"<{len(spec.shape)}q", *spec.shape)
        + struct.pack("<I", _DTYPES.index(spec.dtype.name))
    )


def _encode(
    handle: BinaryIO, tensors: Mapping[str, Array], specs: list[Tensor] | None
) -> None:
    """Write one deterministic invocation without pickle or native pointers."""
    handle.write(struct.pack("<I", len(tensors)))
    for name, value in tensors.items():
        if value.nbytes > _MAX_TENSOR:
            raise ValueError(f"Unsupported tensor size for {name!r}.")
        handle.write(_spec(Tensor(name, value.shape, value.dtype)))
        if value.nbytes:
            dense = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
            handle.write(dense.data.cast("B"))
    if specs is not None:
        handle.write(struct.pack("<I", len(specs)))
        for spec in specs:
            handle.write(_spec(spec))


def _inputs(source: BinaryIO, specs: list[Tensor]) -> dict[str, Array]:
    """Validate every returned input against the model's immutable specifications."""
    expected = {spec.name: spec for spec in specs}
    if _u32(source) != len(expected):
        raise ValueError("Preprocessing returned the wrong tensor count.")
    values: dict[str, Array] = {}
    for _ in specs:
        length = _u32(source)
        if not 0 < length <= 4096:
            raise ValueError("Invalid tensor name in sandbox response.")
        name = _read(source, length).decode()
        spec = expected.get(name)
        if spec is None or name in values or _u32(source) != len(spec.shape):
            raise ValueError(f"Unexpected preprocessing tensor {name!r}.")
        shape = struct.unpack(
            f"<{len(spec.shape)}q", _read(source, 8 * len(spec.shape))
        )
        if shape != spec.shape or _u32(source) != _DTYPES.index(spec.dtype.name):
            raise ValueError(f"Wrong dtype or shape for preprocessing tensor {name!r}.")
        size = prod(shape) * spec.dtype.itemsize
        if not 0 < size <= _MAX_TENSOR:
            raise ValueError(f"Preprocessing tensor {name!r} exceeds the size limit.")
        values[name] = np.frombuffer(
            _read(source, size), dtype=spec.dtype.newbyteorder("<")
        ).reshape(shape)
    if source.read(1):
        raise ValueError("Unexpected preprocessing response data.")
    return values


def _prediction(source: BinaryIO, expected: Task | None) -> tuple[Task, Result]:
    """Decode a bounded response and optionally enforce the declared task.

    Parameters
    ----------
    source
        Binary response written by the isolated C++ runner.
    expected
        Required task type, or None to infer it from the response.

    Returns
    -------
    tuple[Task, Result]
        Detected task type and validated prediction.

    Raises
    ------
    ValueError
        The response has an invalid variant, task mismatch, or invalid payload.
    """
    variant = _u32(source)
    if variant >= len(_TASKS):
        raise ValueError("Postprocessing returned an unknown prediction type.")
    task = _TASKS[variant]
    if expected is not None and task != expected:
        raise ValueError("Postprocessing returned a different task type.")
    masks: dict[str, bytes] = {}

    def read_mask(key: str) -> str:
        """Read a length-prefixed PNG within the tensor byte budget."""
        length = _u32(source)
        if not 0 < length <= _MAX_TENSOR:
            raise ValueError("Prediction mask exceeds the size limit.")
        masks[key] = _read(source, length)
        return key

    result: dict[str, object]
    if task == "classification":
        result = {"class_id": struct.unpack("<q", _read(source, 8))[0]}
    elif task == "semantic_segmentation":
        result = {"mask_file": read_mask("mask")}
    else:
        count = _u32(source)
        if count > 512:
            raise ValueError("Too many predicted objects.")
        objects = []
        for index in range(count):
            class_id, score = struct.unpack("<qf", _read(source, 12))
            geometry = (
                {"box_xyxy": struct.unpack("<4f", _read(source, 16))}
                if task == "detection"
                else {"mask_file": read_mask(str(index))}
            )
            objects.append({"class_id": class_id, "score": score, **geometry})
        result = {"objects": objects}
    if source.read(1):
        raise ValueError("Unexpected postprocessing response data.")

    def load_mask(key: str, binary: bool) -> Mask:
        """Decode an inline runner mask with the dataset limits."""
        return decode_mask(masks.pop(key), binary)

    return task, decode_result(task, Expected.model_validate(result), load_mask)


class _ArgumentComparison(Structure):
    """Describe one libseccomp syscall argument comparison."""

    _fields_ = [
        ("argument", c_uint),
        ("operation", c_int),
        ("mask", c_uint64),
        ("value", c_uint64),
    ]


def _callback_filter(descriptor: int) -> None:
    """Allow threads in one address space while preventing callback subprocesses."""
    seccomp = CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = (c_uint32,)
    seccomp.seccomp_init.restype = c_void_p
    seccomp.seccomp_release.argtypes = (c_void_p,)
    seccomp.seccomp_release.restype = None
    seccomp.seccomp_syscall_resolve_name.argtypes = (c_char_p,)
    seccomp.seccomp_rule_add_array.argtypes = (
        c_void_p,
        c_uint32,
        c_int,
        c_uint,
        POINTER(_ArgumentComparison),
    )
    seccomp.seccomp_export_bpf.argtypes = (c_void_p, c_int)
    context = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise ValueError("Unable to initialize the callback syscall filter.")
    try:
        # clone3 stores its flags behind a pointer. ENOSYS lets libc use clone
        # for threads. A clone without CLONE_THREAD would create a new process.
        not_a_thread = _ArgumentComparison(0, 7, 0x00010000, 0)
        for name, errno, comparison in (
            (b"clone", EPERM, not_a_thread),
            (b"clone3", ENOSYS, None),
            (b"fork", EPERM, None),
            (b"vfork", EPERM, None),
        ):
            number = seccomp.seccomp_syscall_resolve_name(name)
            if number >= 0 and seccomp.seccomp_rule_add_array(
                context,
                0x00050000 | errno,
                number,
                int(comparison is not None),
                None if comparison is None else pointer(comparison),
            ):
                raise ValueError("Unable to configure the callback syscall filter.")
        if seccomp.seccomp_export_bpf(context, descriptor):
            raise ValueError("Unable to export the callback syscall filter.")
    finally:
        seccomp.seccomp_release(context)


class Sandbox:
    """Launch the fixed toolchain under Bubblewrap with no service or device mounts."""

    def __init__(self, root: Path, timeout: int, limit: int) -> None:
        """Store operator-provisioned sandbox and resource configuration."""
        self.root = root.resolve(strict=True)
        self.timeout = timeout
        self.limit = limit
        self.bwrap = shutil.which("bwrap")
        if self.bwrap is None or not (self.root / "usr/bin/g++").is_file():
            raise ValueError("Submission sandbox root or Bubblewrap is unavailable.")

    def _run(
        self,
        command: list[str],
        mounts: dict[str, Path],
        output: Path,
        *,
        callback: bool = True,
    ) -> None:
        """Execute one compile or inference callback with bounded private I/O."""
        output.touch(exist_ok=False)
        args = [
            "prlimit",
            f"--fsize={self.limit}:{self.limit}",
            "--core=0:0",
            "--as=2147483648:2147483648",
            "--nproc=128:128",
            f"--cpu={self.timeout}:{self.timeout}",
            "--",
            str(self.bwrap),
            "--unshare-user",
            "--disable-userns",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-pid",
            "--unshare-uts",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "TMPDIR",
            "/work",
            "--setenv",
            "HOME",
            "/work",
            "--ro-bind",
            str(self.root),
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            str(min(self.limit, 512 * 1024**2)),
            "--tmpfs",
            "/work",
            "--chdir",
            "/work",
        ]
        for target, source in mounts.items():
            args.extend(("--ro-bind", str(source.resolve(strict=True)), target))
        args.extend(("--bind", str(output.resolve()), "/work/response"))
        with (
            TemporaryDirectory(dir=output.parent) as dirname,
            TemporaryFile() as filter_file,
        ):
            fds: tuple[int, ...] = ()
            if callback:
                descriptor = filter_file.fileno()
                _callback_filter(descriptor)
                filter_file.seek(0)
                args.extend(("--seccomp", str(descriptor)))
                fds = (descriptor,)
            diagnostics = Path(dirname) / "diagnostics"
            with diagnostics.open("wb") as log:
                completed = subprocess.run(
                    [*args, "--", *command],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    timeout=self.timeout,
                    check=False,
                    pass_fds=fds,
                )
            if completed.returncode or not 0 < output.stat().st_size <= self.limit:
                with diagnostics.open("rb") as log:
                    message = log.read(4096).decode("utf-8", errors="replace")
                raise ValueError(
                    f"Sandbox process failed ({completed.returncode}): {message}"
                )

    def probe(self) -> None:
        """Verify the namespace and response mount using a trusted command."""
        with TemporaryDirectory() as directory:
            output = Path(directory) / "probe"
            self._run(
                ["/bin/sh", "-ec", "printf ready > /work/response"],
                {},
                output,
            )
            if output.read_bytes() != b"ready":
                raise ValueError("The submission sandbox failed its response probe.")

    def compile(self, source: Path, executable: Path) -> None:
        """Build one submission with its fixed callback interface.

        Parameters
        ----------
        source
            Submitted C++ source. A staged process.cc uses the V2 interface.
        executable
            Path for the compiled runner.

        Raises
        ------
        ValueError
            Compilation failed, or the V2 SDK is absent.
        """
        import shlex

        v2 = source.name == "process.cc"
        has_aip = (self.root / "opt/aip/lib/libaip_vision.so").is_file()
        if v2 and not has_aip:
            raise ValueError(
                "process.cc requires the AIP SDK in the submission sandbox."
            )
        args = [
            "/usr/bin/g++",
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I/work",
            "-I/usr/include/opencv4",
            "-x",
            "c++",
            "/work/user.cpp",
            "/work/submission_tensor.cc",
            "/work/submission_runner.cc",
            "-o",
            "/work/program",
            "-lopencv_core",
            "-lopencv_imgproc",
            "-lopencv_imgcodecs",
        ]
        if has_aip:
            args.extend(
                (
                    "-I/opt/aip/include",
                    "-L/opt/aip/lib",
                    "-Wl,-rpath,/opt/aip/lib",
                    "-laip_vision",
                )
            )
        headers = {}
        if v2:
            args.insert(1, "-DATC_PROCESS_V2")
            headers["/work/atc_submission_v2.h"] = _INCLUDE / "atc_submission_v2.h"
        self._run(
            [
                "/bin/sh",
                "-ec",
                shlex.join(args) + " && cat /work/program > /work/response",
            ],
            {
                "/work/user.cpp": source,
                "/work/atc_submission_v1.h": _INCLUDE / "atc_submission_v1.h",
                "/work/atc_submission_v1.hpp": _INCLUDE / "atc_submission_v1.hpp",
                "/work/submission_tensor.cc": _SDK / "submission_tensor.cc",
                "/work/submission_runner.cc": _SDK / "submission_runner.cc",
                **headers,
            },
            executable,
            callback=False,
        )
        executable.chmod(0o500)

    def invoke(
        self,
        executable: Path,
        tensors: Mapping[str, Array],
        work: Path,
        *,
        specs: list[Tensor] | None = None,
        task: Task | None = None,
        context: tuple[float, ...] | None = None,
    ) -> dict[str, Array] | PreparedInputs | Result | tuple[Task, Result]:
        """Run one callback and decode its bounded output.

        Parameters
        ----------
        executable
            Sandboxed callback program.
        tensors
            Named input tensors supplied to the callback.
        work
            Private workspace for the runner protocol.
        specs
            Required model inputs when running preprocessing.
        task
            Expected prediction type for postprocessing, or None to detect it.
        context
            None for V1, an empty tuple to start V2 preprocessing, or the saved
            context tuple for V2 postprocessing.

        Returns
        -------
        dict[str, Array] or PreparedInputs or Result or tuple[Task, Result]
            Prepared inputs, a prediction for a known task, or a detected task
            paired with its prediction.
        """
        mode = "preprocess" if specs is not None else "postprocess"
        with TemporaryDirectory(dir=work) as directory:
            request, output = (
                Path(directory) / name for name in ("request", "response")
            )
            with request.open("wb") as handle:
                _encode(handle, tensors, specs)
                if context is not None and specs is None:
                    if len(context) > _MAX_CONTEXT or not all(map(isfinite, context)):
                        raise ValueError("Invalid saved preprocessing context.")
                    handle.write(
                        struct.pack(f"<I{len(context)}d", len(context), *context)
                    )
            self._run(
                ["/work/program", mode, "/work/request", "/work/response"],
                {"/work/program": executable, "/work/request": request},
                output,
            )
            with output.open("rb") as response:
                if specs is not None:
                    if context is not None:
                        saved = _read_context(response)
                        return PreparedInputs(_inputs(response, specs), saved)
                    return _inputs(response, specs)
                detected, prediction = _prediction(response, task)
                return prediction if task is not None else (detected, prediction)
