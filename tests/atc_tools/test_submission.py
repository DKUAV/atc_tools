"""Exercise submission inputs, policy, isolation protocol, and phase recovery."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from onnx import TensorProto, helper, save

from atc_tools.model.tensor_io import Array, Tensor, save_outputs
from atc_tools.submission_data import Dataset, Object, Result, Task, agreement
from atc_tools.submission_sandbox import (
    Sandbox,
    _inputs,
    _prediction,
    _read_context,
    _spec,
)
from atc_tools.submission_workflow import run_submission


def _delivery(tmp_path: Path, version: int) -> tuple[Path, Path, dict[str, Any]]:
    """Create an ONNX identity submission for the selected callback version."""
    inputs, work = tmp_path / "input", tmp_path / "work"
    inputs.mkdir()
    work.mkdir()
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["pixels"], ["scores"])],
            "submission",
            [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    save(model, inputs / "model.onnx")
    if version == 1:
        shutil.copyfile(
            Path(__file__).resolve().parents[1] / "service" / "submission_fixture.cc",
            inputs / "algorithm.cpp",
        )
    else:
        (inputs / "process.cc").write_text(
            '#include "atc_submission_v2.h"\n'
            "#include <ascend_inference_process/vision.h>\n"
            "namespace atc::submission::v2 {\n"
            "PreparedInputs Preprocess(const std::vector<NamedView>& images, "
            "const std::vector<InputSpec>& specs) {\n"
            "  const auto* bgr = static_cast<const unsigned char*>(images.at(0).tensor.data);\n"
            "  aip::Tensor value(specs.at(0).info);\n"
            "  const float data[] = {0, static_cast<float>(bgr[2] == 255)};\n"
            "  std::memcpy(value.Data(), data, sizeof(data));\n"
            '  return {{{"pixels", std::move(value)}}, {19.5, 23}};\n'
            "}\n"
            "Prediction Postprocess(const std::vector<NamedView>& outputs, "
            "const std::vector<double>& context) {\n"
            "  const auto* scores = static_cast<const float*>(outputs.at(0).tensor.data);\n"
            "  return Classification{(scores[1] == 1 && context == "
            "std::vector<double>{19.5, 23}) ? 1 : 0};\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
    ok, png = cv2.imencode(".png", np.asarray([[[0, 0, 255]]], dtype=np.uint8))
    assert ok
    with ZipFile(inputs / "dataset.zip", "w") as archive:
        archive.writestr(
            "dataset.json", json.dumps({"version": version, "task": "classification"})
        )
        for split in ("calibration", "validation"):
            sample: dict[str, object] = {"inputs": {"pixels": "image.png"}}
            if split == "validation":
                sample["expected"] = {"class_id": 1}
            archive.writestr(f"{split}/001/sample.json", json.dumps(sample))
            archive.writestr(f"{split}/001/image.png", png.tobytes())
    return (
        inputs,
        work,
        {
            "shapes": {},
            "device": None,
            "simulated": True,
            "image": "test",
            "processing_api": version,
            "scratch_bytes": 32 * 1024**2,
            "limit_bytes": 16 * 1024**2,
            "policies": {"classification": {"threshold": 1.0}},
        },
    )


@pytest.fixture
def delivery(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Provide one legacy identity submission to the regression tests."""
    return _delivery(tmp_path, 1)


class FixtureSandbox(Sandbox):
    """Substitute the CPU callback boundary while retaining real ONNX inference."""

    def __init__(self, class_override: int | None = None) -> None:
        """Record the number of compile and callback requests."""
        self.compiles = 0
        self.preprocess = 0
        self.class_override = class_override

    def compile(self, source: Path, executable: Path) -> None:
        """Produce a checkpoint showing the submitted source was staged."""
        self.compiles += 1
        executable.write_bytes(source.read_bytes())

    def invoke(
        self,
        executable: Path,
        tensors: Mapping[str, Array],
        work: Path,
        *,
        specs: list[Tensor] | None = None,
        task: Task | None = None,
        context: tuple[float, ...] | None = None,
    ) -> dict[str, Array] | Result:
        """Implement the fixture's small RGB model with predictable results."""
        assert context is None
        if specs is not None:
            self.preprocess += 1
            assert tensors["pixels"].tolist() == [[[255, 0, 0]]]
            assert [spec.name for spec in specs] == ["pixels"]
            return {"pixels": np.asarray([[0.0, 1.0]], dtype=np.float32)}
        assert task == "classification"
        label = self.class_override
        return Result(
            class_id=int(np.argmax(tensors["scores"])) if label is None else label
        )


def test_workflow_runs_both_devices_and_resumes_int8(
    delivery: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fixed compilation and device placement with a recoverable interruption."""
    inputs, work, request = delivery
    request.update(simulated=False, device=5)
    sandbox = FixtureSandbox()
    builds: list[tuple[str, str]] = []
    attempts: list[str] = []
    should_fail = True

    def compile_model(
        model: Path, directory: Path, target: str, precision: str, shape: str
    ) -> Path:
        """Produce a stub OM at the same path as the vendor compiler."""
        builds.append((target, precision))
        directory.mkdir()
        path = directory / "model.om"
        path.write_bytes(b"OM")
        return path

    def calibrate(model: Path, *_args: object) -> Path:
        """Retain the stub ONNX as the quantized deployment input."""
        return model

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        """Produce deterministic OM results and inject one retryable INT8 fault."""
        if command[0] == "msprof":
            destination = Path(
                next(
                    arg.removeprefix("--output=")
                    for arg in command
                    if arg.startswith("--output=")
                )
            )
            destination.mkdir()
            (destination / "trace.csv").write_text("clock\n1\n", encoding="utf-8")
        else:
            nonlocal should_fail
            model = Path(command[3])
            assert model.name == "910B2.om"
            assert command[-2:] == ["--physical-device", "5"]
            precision = model.parent.name.split("_")[0]
            attempts.append(precision)
            if precision == "int8" and should_fail:
                should_fail = False
                raise subprocess.CalledProcessError(1, command)
            raw = Path(command[5])
            data = [[0.0, 1.0]] if precision == "fp16" else [[1.0, 0.0]]
            save_outputs(
                raw / "001", {"producer:0:scores": np.asarray(data, dtype=np.float32)}
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("atc_tools.submission_workflow._compile", compile_model)
    monkeypatch.setattr("atc_tools.submission_workflow._calibrate", calibrate)
    monkeypatch.setattr("atc_tools.submission_workflow.subprocess.run", run)
    with pytest.raises(subprocess.CalledProcessError):
        run_submission(inputs, work, request, sandbox)
    run_submission(inputs, work, request, sandbox)
    assert sandbox.compiles == 1 and sandbox.preprocess == 2
    assert builds == [
        ("910B2", "fp16"),
        ("310B4", "fp16"),
        ("910B2", "int8"),
        ("310B4", "int8"),
    ]
    assert attempts == ["fp16", "int8", "int8"]
    report = json.loads(
        (work / "stages/compare/agreement.json").read_text(encoding="utf-8")
    )
    assert report["passed"] and report["means"] == {
        "onnx": 1,
        "fp16_run": 1,
        "int8_run": 0,
    }
    assert (work / "stages/profile/int8-910B2.zip").is_file()


def test_split_dataset_checks_roles_and_shared_limit(
    delivery: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Read both split archives and reject swapped files or a combined overflow."""
    inputs, _, _ = delivery
    calibration = inputs / "calibration.zip"
    validation = inputs / "validation.zip"
    with (
        ZipFile(inputs / "dataset.zip") as combined,
        ZipFile(calibration, "w") as calibration_output,
        ZipFile(validation, "w") as validation_output,
    ):
        for name in combined.namelist():
            target = (
                calibration_output
                if name.startswith("calibration/")
                else validation_output
            )
            target.writestr(name, combined.read(name))
    with (
        ZipFile(calibration) as calibration_input,
        ZipFile(validation) as validation_input,
    ):
        budget = sum(
            member.file_size
            for archive in (calibration_input, validation_input)
            for member in archive.infolist()
        )
        dataset = Dataset(calibration_input, budget, validation=validation_input)
        assert dataset.samples == {"calibration": ["001"], "validation": ["001"]}
        assert dataset.sample("calibration", "001", {"pixels"}).expected is None
        expected = dataset.sample("validation", "001", {"pixels"}).expected
        assert expected is not None
        assert dataset.golden("001", expected).class_id == 1
        with pytest.raises(ValueError, match="expanded-size limit"):
            Dataset(calibration_input, budget - 1, validation=validation_input)
        with pytest.raises(ValueError, match="in the calibration ZIP"):
            Dataset(validation_input, budget, validation=calibration_input)


def test_dataset_and_protocol_reject_unexpected_fields(
    delivery: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Reject unsafe archive entries, mismatched inputs, and trailing wire data."""
    inputs, _, _ = delivery
    path = inputs / "dataset.zip"
    with ZipFile(path) as archive:
        dataset = Dataset(archive, 32 * 1024**2)
        with pytest.raises(ValueError, match="Invalid inputs"):
            dataset.sample("validation", "001", {"wrong-name"})
    with ZipFile(path, "a") as archive:
        archive.writestr("../outside.txt", "unsafe path")
    with (
        ZipFile(path) as archive,
        pytest.raises(ValueError, match="Invalid dataset member"),
    ):
        Dataset(archive, 32 * 1024**2)
    spec = Tensor("pixels", (1, 2), np.dtype("float32"))
    extra = Tensor("aux", (1,), np.dtype("int64"))
    wire = struct.pack("<I", 1) + _spec(spec) + struct.pack("<ff", 0.0, 1.0)
    assert _inputs(BytesIO(wire), [spec])["pixels"].tolist() == [[0.0, 1.0]]
    with pytest.raises(ValueError, match="Unexpected preprocessing response data"):
        _inputs(BytesIO(wire + b"x"), [spec])
    reversed_wire = (
        struct.pack("<I", 2) + _spec(extra) + struct.pack("<q", 2**54) + wire[4:]
    )
    values = _inputs(BytesIO(reversed_wire), [spec, extra])
    assert values["aux"].tolist() == [2**54]


def test_prediction_variant_detection() -> None:
    """Infer empty prediction variants from the wire tag and reject mismatches."""
    detection = struct.pack("<II", 1, 0)
    instances = struct.pack("<II", 3, 0)
    assert _prediction(BytesIO(detection), None) == ("detection", Result())
    assert _prediction(BytesIO(instances), None) == ("instance_segmentation", Result())
    with pytest.raises(ValueError, match="different task type"):
        _prediction(BytesIO(detection), "instance_segmentation")
    with pytest.raises(ValueError, match="unknown prediction type"):
        _prediction(BytesIO(struct.pack("<I", 4)), None)


def test_all_prediction_agreements() -> None:
    """Cover four result schemas including empty and overlapping object matches."""
    assert agreement("classification", Result(class_id=1), Result(class_id=2), 0.5) == 0
    box = Object(1, box=(0, 0, 4, 4))
    other_class = Object(2, box=(0, 0, 4, 4))
    assert (
        agreement(
            "detection", Result(objects=(box,)), Result(objects=(box, other_class)), 0.5
        )
        == 0.5
    )
    assert agreement("detection", Result(), Result(), 0.5) == 1
    truth = np.asarray([[0, 1]], dtype=np.uint16)
    different = np.asarray([[1, 1]], dtype=np.uint16)
    assert (
        agreement(
            "semantic_segmentation", Result(mask=truth), Result(mask=different), 0.5
        )
        == 0.25
    )
    mask = np.asarray([[1, 0]], dtype=np.uint8)
    instance = Result(objects=(Object(1, mask=mask), Object(2, mask=mask)))
    assert agreement("instance_segmentation", instance, instance, 0.5) == 1


@pytest.mark.parametrize(("limit", "selected"), [(None, 16), (1, 1)])
def test_calibration_limit_preserves_order_and_validation(
    delivery: tuple[Path, Path, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    selected: int,
) -> None:
    """Use the first numeric calibration IDs and still compare all validation samples.

    Parameters
    ----------
    delivery
        One-sample submission that is extended with out-of-order sample IDs.
    monkeypatch
        Replaces vendor calibration to record the selected samples.
    limit
        Startup limit passed through the worker request, or None for the default.
    selected
        Expected number of calibration samples sent to AMCT.
    """
    inputs, work, request = delivery
    with ZipFile(inputs / "dataset.zip", "a") as archive:
        for split, identifiers in (
            ("calibration", range(20, 1, -1)),
            ("validation", [2]),
        ):
            for filename in ("sample.json", "image.png"):
                content = archive.read(f"{split}/001/{filename}")
                for identifier in identifiers:
                    archive.writestr(f"{split}/{identifier}/{filename}", content)
    if limit is not None:
        request["max_calibration_samples"] = limit

    def calibrate(model: Path, samples: list[Path], *_args: object) -> Path:
        """Check the selected sample order and return the fixture ONNX.

        Parameters
        ----------
        model
            Fixture ONNX used by the simulated compile stage.
        samples
            Prepared directories to pass to AMCT.
        *_args
            Other calibration inputs supplied by the workflow.

        Returns
        -------
        Path
            Original ONNX for the simulated workflow.
        """
        assert [sample.name for sample in samples] == [
            "001",
            *map(str, range(2, selected + 1)),
        ]
        return model

    monkeypatch.setattr("atc_tools.submission_workflow._calibrate", calibrate)
    run_submission(inputs, work, request, FixtureSandbox())
    report = json.loads(
        (work / "stages/compare/agreement.json").read_text(encoding="utf-8")
    )
    assert report["samples"]["fp16_run"] == {"001": 1.0, "2": 1.0}


def test_fp16_rejection_stops_before_profiling(
    delivery: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Keep the agreement report when the FP16 golden policy is not met."""
    inputs, work, request = delivery
    run_submission(inputs, work, request, FixtureSandbox(class_override=0))
    report = json.loads(
        (work / "stages/compare/agreement.json").read_text(encoding="utf-8")
    )
    assert report["passed"] is False and report["means"]["fp16_run"] == 0.0
    assert not (work / "stages/profile").exists()


def test_native_sandbox(delivery: tuple[Path, Path, dict[str, Any]]) -> None:
    """Exercise real OpenCV, C++17 callbacks, and ONNX on a Linux sandbox host."""
    root = os.getenv("ATC_TEST_SUBMISSION_ROOTFS")
    if not root:
        pytest.skip("Set ATC_TEST_SUBMISSION_ROOTFS for the real sandbox smoke.")
    inputs, work, request = delivery
    sandbox = Sandbox(Path(root), 60, 16 * 1024**2)
    run_submission(inputs, work, request, sandbox)
    report = json.loads(
        (work / "stages/compare/agreement.json").read_text(encoding="utf-8")
    )
    assert report["passed"] and report["simulated"]
    program = work / "stages/intake/program"
    output = np.zeros((1, 2), dtype=np.float32)
    detection = sandbox.invoke(program, {"detection": output}, work, task="detection")
    assert isinstance(detection, Result) and detection.objects[0].box == (0, 0, 1, 1)
    semantic = sandbox.invoke(
        program, {"semantic_segmentation": output}, work, task="semantic_segmentation"
    )
    assert isinstance(semantic, Result) and semantic.mask is not None
    assert semantic.mask.dtype == np.uint16 and semantic.mask.tolist() == [[7, 7]]
    instances = sandbox.invoke(
        program, {"instance_segmentation": output}, work, task="instance_segmentation"
    )
    assert isinstance(instances, Result) and instances.objects[0].mask is not None
    assert instances.objects[0].mask.tolist() == [[0, 1]]


def test_native_process_v2(tmp_path: Path) -> None:
    """Run V2 BGR and the same persisted context through all three backends."""
    root = os.getenv("ATC_TEST_SUBMISSION_ROOTFS")
    if not root:
        pytest.skip("Set ATC_TEST_SUBMISSION_ROOTFS for the real sandbox smoke.")
    inputs, work, request = _delivery(tmp_path, 2)
    run_submission(inputs, work, request, Sandbox(Path(root), 60, 16 * 1024**2))
    intake = work / "stages/intake/validation/001"
    assert json.loads((intake / "preprocess.json").read_text()) == [19.5, 23]
    np.testing.assert_array_equal(np.load(intake / "input_0.npy"), [[0, 1]])
    report = json.loads((work / "stages/compare/agreement.json").read_text())
    assert report["passed"] and set(report["means"].values()) == {1.0}


def test_v2_context_is_bounded() -> None:
    """Reject oversized and nonfinite numeric state from the sandbox."""
    assert _read_context(BytesIO(struct.pack("<I2d", 2, 19.5, 23))) == (19.5, 23)
    with pytest.raises(ValueError, match="Too many"):
        _read_context(BytesIO(struct.pack("<I", 65)))
    with pytest.raises(ValueError, match="finite"):
        _read_context(BytesIO(struct.pack("<Id", 1, float("nan"))))
