"""Verify the real INT8 workflow contract with controlled vendor commands."""

import json
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from onnx import TensorProto, helper, save

from atc_tools.executor import main as execute_task
from atc_tools.inference import workflow_om
from atc_tools.model.tensor_io import Array, Tensor, read_outputs, save_outputs
from atc_tools.submission_data import Result, Task
from atc_tools.submission_sandbox import Sandbox
from atc_tools.workflow import run_workflow
from atc_tools.workflow_archive import pack_results, unpack_results


@pytest.mark.parametrize("cpp", ["none", "success", "error", "mismatch"])
def test_real_workflow_build_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpp: str
) -> None:
    """Use separate compile and device phases and publish both INT8 verdicts.

    Parameters
    ----------
    tmp_path, monkeypatch
        Private task paths and replacements for the Ascend subprocesses.
    cpp
        Built-in preprocessing, successful callbacks, or invalid postprocessing.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    inputs, build, verify = (tmp_path / name for name in ("input", "build", "verify"))
    source = inputs / "model.onnx"
    for folder in (inputs, inputs / "dataset", build, verify):
        folder.mkdir()
    value = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "workflow",
        [value],
        [output],
    )
    save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        ),
        source,
    )
    np.save(
        inputs / "dataset" / "batch.npy",
        np.asarray([[1, 1]], dtype=np.float32),
        allow_pickle=False,
    )
    if cpp != "none":
        ok, image = cv2.imencode(".png", np.asarray([[[0, 0, 255]]], dtype=np.uint8))
        assert ok
        (inputs / "dataset" / "batch.npy").unlink()
        (inputs / "dataset" / "batch.png").write_bytes(image.tobytes())
        (inputs / "algorithm.cpp").write_text("// Callback fixture", encoding="utf-8")

        def init_callback(
            _sandbox: Sandbox, root: Path, timeout: int, limit: int
        ) -> None:
            """Check how the executor carries startup sandbox settings."""
            assert root == tmp_path and timeout == 10 and limit == 1024**2

        def compile_callback(_sandbox: Sandbox, source: Path, executable: Path) -> None:
            """Represent the sandbox-compiled program in each workflow phase."""
            executable.write_bytes(source.read_bytes())

        def invoke_callback(
            _sandbox: Sandbox,
            executable: Path,
            values: Mapping[str, Array],
            _work: Path,
            *,
            specs: list[Tensor] | None = None,
            task: Task | None = None,
        ) -> dict[str, Array] | tuple[Task, Result]:
            """Check named inputs and simulate the variant reported by the runner."""
            assert executable.is_file()
            if specs is not None:
                assert specs[0].name == "input"
                assert values["input"].tolist() == [[[255, 0, 0]]]
                return {"input": np.asarray([[1, 1]], dtype=np.float32)}
            assert task is None and list(values) == ["output"]
            if cpp == "error":
                raise ValueError("Fixture postprocessing rejected an output.")
            if cpp == "mismatch" and values["output"][0, 0] == 3:
                return "detection", Result()
            return "classification", Result(class_id=int(np.argmax(values["output"])))

        monkeypatch.setattr(Sandbox, "__init__", init_callback)
        monkeypatch.setattr(Sandbox, "compile", compile_callback)
        monkeypatch.setattr(Sandbox, "invoke", invoke_callback)
    commands: list[str] = []
    device_arguments: list[list[str]] = []
    deployment: Path | None = None

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        """Produce the expected vendor artifacts from the fixed command contract.

        Parameters
        ----------
        command
            Argument vector supplied by the workflow.
        **_kwargs
            Subprocess control options.

        Returns
        -------
        subprocess.CompletedProcess
            Successful synthetic exit status.
        """
        nonlocal deployment
        if command[0] == "bash":
            destination = Path(command[command.index("--output-dir") + 1])
            destination.mkdir()
            if command[1].endswith("quantize_model.sh"):
                commands.append("quantize")
                assert "input:1,2" in command and "float32" in command
                deployment = destination / "model_deploy_model.onnx"
                deployment.write_bytes(source.read_bytes())
            else:
                assert "Ascend910B2" in command
                is_baseline = "--precision_mode_v2=origin" in command
                model_path = Path(command[command.index("--model") + 1])
                assert model_path == (source if is_baseline else deployment)
                commands.append("baseline" if is_baseline else "compile")
                (destination / "model.om").write_bytes(
                    b"baseline" if is_baseline else b"int8"
                )
        elif command[0] == "python3.11":
            commands.append("infer")
            model = Path(command[3]).read_bytes()
            device_arguments.append(command[6:])
            outputs = Path(command[5]) / "00000000"
            save_outputs(
                outputs,
                {
                    ("output" if cpp == "none" else "producer:0:output"): np.asarray(
                        [[1, 1] if model == b"baseline" else [3, 3]], dtype=np.float32
                    )
                },
            )
        else:
            assert command[0] == "msprof"
            commands.append("profile")
            application = shlex.split(command[1].removeprefix("--application="))
            device_arguments.append(application[5:])
            profile = Path(
                next(
                    arg.split("=", 1)[1]
                    for arg in command
                    if arg.startswith("--output=")
                )
            )
            profile.mkdir()
            (profile / "summary.csv").write_text(
                "name,duration\npass,1\n", encoding="utf-8"
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("atc_tools.workflow.subprocess.run", run)
    request: dict[str, Any] = {
        "simulated": False,
        "preset": "910b2-int8",
        "limit_bytes": 1024**2,
        "workflow": {
            "target": "910B2",
            "precision": "int8",
            "calibration": [["batch"]],
            "validation": [["batch"]],
            "compare": True,
            "profile": True,
            "shapes": {},
            "preparation": {
                "layout": "auto",
                "geometry": "keep",
                "values": "raw",
                "raw_inputs": {},
            },
        },
    }
    if cpp != "none":
        request["workflow"]["cpp"] = {"source_id": "fixture"}
        request["callback_sandbox"] = {"root": str(tmp_path), "timeout": 10}
    run_workflow(inputs, build, {**request, "phase": "build"})
    assert commands == ["quantize", "compile", "baseline"]
    (inputs / "primary.om").write_bytes((build / "model.om").read_bytes())
    (inputs / "baseline.om").write_bytes((build / "baseline.om").read_bytes())
    run_workflow(inputs, verify, {**request, "phase": "verify", "physical_device": 5})
    assert commands == ["quantize", "compile", "baseline", "infer", "infer", "profile"]
    assert device_arguments == [["--physical-device", "5"]] * 3
    accuracy = json.loads((verify / "accuracy.json").read_text(encoding="utf-8"))
    if cpp == "success":
        assert accuracy["summary"]["postprocess"] == {
            "scores": {"onnx_vs_om": 1.0, "floating_om_vs_int8_om": 1.0},
            "errors": 0,
            "task": "classification",
        }
    elif cpp in {"error", "mismatch"}:
        assert accuracy["summary"]["postprocess"] == {"scores": {}, "errors": 1}
        message = (
            "different task type" if cpp == "mismatch" else "Fixture postprocessing"
        )
        assert message in accuracy["samples"][0]["postprocess"]["error"]
    else:
        assert "postprocess" not in accuracy["summary"]
    assert (
        json.loads((verify / "accuracy-onnx-vs-int8.json").read_text(encoding="utf-8"))[
            "failed_samples"
        ]
        == 1
    )
    assert (
        json.loads((verify / "accuracy-fp-vs-int8.json").read_text(encoding="utf-8"))[
            "failed_samples"
        ]
        == 1
    )
    assert (
        json.loads((verify / "accuracy-summary.json").read_text(encoding="utf-8"))[
            "passed"
        ]
        is False
    )
    with ZipFile(verify / "profiling.zip") as archive:
        profile = json.loads(archive.read("profiling.json"))
        assert profile["samples"] == 1
        assert profile["simulated"] is False
        assert profile["collection_wall_seconds"] >= 0
        assert profile["collection_files"] == 1
        assert profile["collection_bytes"] == len(archive.read("summary.csv"))

    inference = tmp_path / "standalone"
    inference.mkdir()
    standalone = {**request["workflow"], "action": "run_npu"}
    (inputs / "request.json").write_text(
        json.dumps(
            {**request, "version": 1, "workflow": standalone, "physical_device": 0}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ATC_TASK_INPUT", str(inputs))
    monkeypatch.setenv("ATC_TASK_OUTPUT", str(inference))
    assert execute_task() == 0
    assert commands[-1] == "infer"
    assert device_arguments[-1] == ["--physical-device", "0"]
    assert (inference / "tensors.zip").is_file()


@pytest.mark.parametrize("status", [0, 107001])
def test_vendor_runner_maps_physical_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """Open AIS Bench on the mapped CANN device or report a mapping failure.

    Parameters
    ----------
    tmp_path, monkeypatch
        Task paths and mocked CANN and AIS Bench entry points.
    status
        Status returned by the native device mapping call.
    """
    model = tmp_path / "primary.om"
    monkeypatch.setattr(
        sys,
        "argv",
        ["workflow_om", str(model), str(tmp_path), "--physical-device", "5"],
    )
    library = Mock()

    def lookup(physical_id: int, user_id: Any) -> int:
        """Write the mapped device to the CANN output parameter.

        Parameters
        ----------
        physical_id
            Requested host device.
        user_id
            Pointer to the output device ID.

        Returns
        -------
        int
            Test status for the mapping call.
        """
        assert physical_id == 5
        user_id.contents.value = 1
        return status

    library.aclrtGetLogicDevIdByPhyDevId.side_effect = lookup
    monkeypatch.setattr(workflow_om, "CDLL", Mock(return_value=library))
    session = Mock()
    session.get_outputs.return_value = []
    open_session = Mock(return_value=session)
    monkeypatch.setattr(workflow_om, "create_session", open_session)
    monkeypatch.setattr(workflow_om, "describe_inputs", Mock(return_value=[]))
    if status:
        with pytest.raises(RuntimeError, match="Cannot map physical NPU 5"):
            workflow_om.main()
        open_session.assert_not_called()
    else:
        assert workflow_om.main() == 0
        open_session.assert_called_once_with(model, 1)
        session.free_resource.assert_called_once_with()


def test_tensor_archives_share_the_payload_limit(tmp_path: Path) -> None:
    """Compare archives written at the tensor budget without counting the header.

    Parameters
    ----------
    tmp_path
        Temporary output and extraction directories.
    """
    root, archive = tmp_path / "samples", tmp_path / "tensors.zip"
    sample = root / "00000000"
    sample.parent.mkdir()
    outputs: dict[str, Array] = {"output": np.zeros(32_768, dtype=np.float32)}
    save_outputs(sample, outputs)
    limit = sum(path.stat().st_size for path in sample.iterdir())
    pack_results(root, archive, False, limit)
    assert not unpack_results(archive, tmp_path / "unpacked", limit)
    np.testing.assert_array_equal(
        read_outputs(tmp_path / "unpacked" / sample.name)["output"], outputs["output"]
    )
    with pytest.raises(ValueError, match="oversized tensor archive"):
        unpack_results(archive, tmp_path / "oversized", limit - 1)
