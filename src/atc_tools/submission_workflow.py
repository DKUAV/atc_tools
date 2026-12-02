"""Run the fixed submission workflow with independently restartable stages."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from atc_tools import DEFAULT_MAX_CALIBRATION_SAMPLES
from atc_tools.model.onnx import inspect_onnx
from atc_tools.model.tensor_io import Array, read_outputs
from atc_tools.model.workflow_inputs import model_inputs
from atc_tools.submission_data import (
    AcceptancePolicy,
    Dataset,
    Object,
    Result,
    agreement,
)
from atc_tools.submission_sandbox import Sandbox
from atc_tools.workflow import (
    _calibrate,
    _cann_version,
    _compile,
    _cpu_outputs,
    _profile,
    _shape_argument,
    _vendor_om,
    write_snapshot,
)

STAGES = (
    "intake",
    "onnx",
    "fp16_compile",
    "fp16_run",
    "quantize",
    "int8_compile",
    "int8_run",
    "compare",
    "profile",
    "archive",
)
TARGETS = ("910B2", "310B4")


def _save_prediction(path: Path, result: Result) -> None:
    """Persist a validated prediction and its optional mask arrays."""
    path.mkdir()
    if result.mask is not None:
        np.save(path / "semantic.npy", result.mask, allow_pickle=False)
    objects = []
    for index, item in enumerate(result.objects):
        if item.mask is not None:
            np.save(path / f"{index}.npy", item.mask, allow_pickle=False)
        objects.append(
            {"class_id": item.class_id, "box": item.box, "mask": item.mask is not None}
        )
    write_snapshot(
        path / "prediction.json", {"class_id": result.class_id, "objects": objects}
    )


def _load_prediction(path: Path) -> Result:
    """Load a prediction previously checked by the platform."""
    data = json.loads((path / "prediction.json").read_text(encoding="utf-8"))
    semantic = path / "semantic.npy"
    return Result(
        data["class_id"],
        tuple(
            Object(
                item["class_id"],
                tuple(item["box"]) if item["box"] is not None else None,
                np.load(path / f"{index}.npy", allow_pickle=False)
                if item["mask"]
                else None,
            )
            for index, item in enumerate(data["objects"])
        ),
        np.load(semantic, allow_pickle=False) if semantic.is_file() else None,
    )


def _rename_outputs(outputs: dict[str, Array], names: list[str]) -> dict[str, Array]:
    """Map runtime output aliases without guessing when names are ambiguous."""
    exact = set(outputs) & set(names)

    def is_alias(key: str, name: str) -> bool:
        """Recognize the ATC ONNX operator:index:output descriptor."""
        if key == name + ":0":
            return True
        operator, delimiter, index = key.removesuffix(":" + name).rpartition(":")
        return bool(
            key.endswith(":" + name)
            and operator
            and delimiter
            and index.isascii()
            and index.isdecimal()
        )

    normalized = {
        name: [name]
        if name in exact
        else [key for key in outputs if key not in exact and is_alias(key, name)]
        for name in names
    }
    if (
        len(outputs) != len(names)
        or any(len(matches) != 1 for matches in normalized.values())
        or len({matches[0] for matches in normalized.values()}) != len(names)
    ):
        raise ValueError(
            f"Cannot map OM output names {list(outputs)} to ONNX names {names}."
        )
    return {name: outputs[matches[0]] for name, matches in normalized.items()}


def run_submission(
    inputs: Path, work: Path, request: dict[str, Any], sandbox: Sandbox
) -> None:
    """Verify one submission and checkpoint each trusted stage result.

    Parameters
    ----------
    inputs, work
        Read-only revision inputs and writable execution checkpoint directory.
    request
        Immutable operator settings and per-attempt assigned device.
    sandbox
        Dedicated compiler and callback execution boundary.
    """
    model = inputs / "model.onnx"
    stage_dir = work / "stages"
    stage_dir.mkdir(exist_ok=True)
    metadata = inspect_onnx(model, require_embedded=True)
    tensors = model_inputs(metadata, request.get("shapes", {}))
    output_names = [output["name"] for output in metadata["outputs"]]
    simulated: bool = request["simulated"]
    device: int | None = request["device"]
    if device is None and not simulated:
        raise ValueError("Production submissions require the assigned 910B2 device.")
    progress_path = work / "progress.json"
    progress: dict[str, dict[str, str]] = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {}
    )
    program = stage_dir / "intake" / "program"

    def step(name: str, action: Callable[[Path], None]) -> None:
        """Run one stage or reuse the previous complete checkpoint."""
        final = stage_dir / name
        if final.is_dir():
            progress.setdefault(name, {})["state"] = "succeeded"
            write_snapshot(progress_path, progress)
            return
        pending = stage_dir / (name + ".partial")
        if pending.exists():
            shutil.rmtree(pending)
        pending.mkdir()
        progress[name] = {
            "state": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        write_snapshot(progress_path, progress)
        print(f"Submission stage {name} started.", flush=True)
        try:
            action(pending)
            pending.rename(final)
        except Exception:
            progress[name]["state"] = "failed"
            raise
        else:
            progress[name]["state"] = "succeeded"
        finally:
            progress[name]["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_snapshot(progress_path, progress)

    with ExitStack() as stack:
        split = request.get("calibration") is not None
        archive = stack.enter_context(
            ZipFile(inputs / ("calibration.zip" if split else "dataset.zip"))
        )
        validation_archive = (
            stack.enter_context(ZipFile(inputs / "validation.zip")) if split else None
        )
        dataset = Dataset(
            archive, request["scratch_bytes"], validation=validation_archive
        )
        policy = AcceptancePolicy.model_validate(
            request["policies"].get(dataset.info.task)
        )
        sample_names = set(tensor.name for tensor in tensors)

        def prepare(destination: Path) -> None:
            """Validate golden data and run the submitted preprocessing for each split."""
            write_snapshot(destination / "model.json", metadata)
            sandbox.compile(inputs / "algorithm.cpp", destination / "program")
            for split, keys in dataset.samples.items():
                for key in keys:
                    info = dataset.sample(split, key, sample_names)
                    if info.expected is not None:
                        dataset.golden(key, info.expected)
                    images = {
                        name: dataset.image(f"{split}/{key}", filename)
                        for name, filename in info.inputs.items()
                    }
                    output = sandbox.invoke(
                        destination / "program", images, destination, specs=tensors
                    )
                    if not isinstance(output, dict):
                        raise ValueError("Preprocessing did not return tensor inputs.")
                    directory = destination / split / key
                    directory.mkdir(parents=True)
                    for index, tensor in enumerate(tensors):
                        np.save(
                            directory / f"input_{index}.npy",
                            output[tensor.name],
                            allow_pickle=False,
                        )

        def execute(destination: Path, precision: str | None) -> None:
            """Run the requested ONNX or OM then invoke the user postprocessor."""
            raw = destination / "raw"
            raw.mkdir()
            if precision is None or simulated:
                _cpu_outputs(model, validation, tensors, raw)
            else:
                subprocess.run(
                    _vendor_om(
                        stage_dir / f"{precision}_compile" / "910B2.om",
                        validation[0].parent,
                        raw,
                        physical_device=device,
                    ),
                    check=True,
                )
            for sample in validation:
                values = _rename_outputs(read_outputs(raw / sample.name), output_names)
                output = sandbox.invoke(
                    program, values, destination, task=dataset.info.task
                )
                if not isinstance(output, Result):
                    raise ValueError("Postprocessing did not return a prediction.")
                _save_prediction(destination / sample.name, output)
            shutil.rmtree(raw)

        def compile_models(destination: Path, source: Path, precision: str) -> None:
            """Compile both required SoCs under the fixed precision preset."""
            for target in TARGETS:
                suffix = ".simulated" if simulated else ".om"
                final = destination / f"{target}{suffix}"
                if simulated:
                    final.write_text(
                        f"Simulated {target} {precision} build\n", encoding="utf-8"
                    )
                else:
                    mode = "fp16" if precision == "fp16" else "int8"
                    result = _compile(
                        source,
                        destination / target,
                        target,
                        mode,
                        _shape_argument(tensors),
                    )
                    result.rename(final)
                    shutil.rmtree(destination / target)

        def quantize(destination: Path) -> None:
            """Produce the quantized deployment ONNX for both INT8 builds."""
            limit = request.get(
                "max_calibration_samples", DEFAULT_MAX_CALIBRATION_SAMPLES
            )
            source = _calibrate(
                model, calibration[:limit], tensors, destination, simulated
            )
            shutil.copyfile(source, destination / "model.onnx")

        def compare_predictions(destination: Path) -> None:
            """Write all three golden agreements and apply only the FP16 threshold."""
            lanes = ("onnx", "fp16_run", "int8_run")
            scores: dict[str, dict[str, float]] = {lane: {} for lane in lanes}
            for sample in validation:
                info = dataset.sample("validation", sample.name, sample_names)
                assert info.expected is not None
                golden = dataset.golden(sample.name, info.expected)
                for lane in lanes:
                    result = _load_prediction(stage_dir / lane / sample.name)
                    scores[lane][sample.name] = agreement(
                        dataset.info.task, golden, result, policy.match_iou
                    )
            means = {
                lane: sum(samples.values()) / len(samples)
                for lane, samples in scores.items()
            }
            write_snapshot(
                destination / "agreement.json",
                {
                    "task": dataset.info.task,
                    "simulated": simulated,
                    "policy": policy.model_dump(),
                    "means": means,
                    "samples": scores,
                    "passed": means["fp16_run"] >= policy.threshold,
                },
            )

        def profile(destination: Path) -> None:
            """Collect same-input profiling for both 910B2 variants."""
            for precision in ("fp16", "int8"):
                _profile(
                    stage_dir / f"{precision}_compile" / "910B2.om",
                    validation,
                    destination / (precision + "-raw"),
                    simulated,
                    destination / f"{precision}-910B2.zip",
                    request["limit_bytes"],
                    physical_device=device,
                )
                raw = destination / (precision + "-raw")
                if raw.exists():
                    shutil.rmtree(raw)
            root = request.get("sandbox_root")
            toolchain = Path(root) / "etc/atc-submission-toolchain" if root else None
            write_snapshot(
                destination / "runtime.json",
                {
                    "image": request["image"],
                    "cann": _cann_version(),
                    "aip_revision": request.get("aip_revision"),
                    "sandbox_packages": (
                        toolchain.read_text(encoding="utf-8").splitlines()
                        if toolchain and toolchain.is_file()
                        else []
                    ),
                    "simulated": simulated,
                    "targets": {
                        "910B2": "device verification",
                        "310B4": "compile only",
                    },
                },
            )

        step("intake", prepare)
        calibration, validation = (
            [stage_dir / "intake" / split / key for key in dataset.samples[split]]
            for split in ("calibration", "validation")
        )
        step("onnx", lambda path: execute(path, None))
        step("fp16_compile", lambda path: compile_models(path, model, "fp16"))
        step("fp16_run", lambda path: execute(path, "fp16"))
        step("quantize", quantize)
        step(
            "int8_compile",
            lambda path: compile_models(
                path, stage_dir / "quantize/model.onnx", "int8"
            ),
        )
        step("int8_run", lambda path: execute(path, "int8"))
        step("compare", compare_predictions)
        if json.loads(
            (stage_dir / "compare/agreement.json").read_text(encoding="utf-8")
        )["passed"]:
            step("profile", profile)
