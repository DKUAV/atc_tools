"""Exercise real AMCT and ATC with an isolated attention MatMul."""

import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from compile_smoke import download, save_log
from onnx import ModelProto, TensorProto, helper
from smoke import await_job, request

INPUTS = (("x1", (1, 2, 64, 1024)), ("x2", (1, 2, 1024, 1024)))


def attention_model() -> ModelProto:
    """Create a small ONNX model with two runtime MatMul operands.

    Returns
    -------
    ModelProto
        Validated ONNX model with the batch and matrix dimensions from the failure.
    """
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x1", "x2"], ["y"], name="/attn/MatMul_1")],
        "attention_matmul",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in INPUTS
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, INPUTS[0][1])],
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def quantized_matmul(model: ModelProto) -> bool:
    """Check that the deployment graph exercises quantized MatMul.

    Parameters
    ----------
    model
        ONNX deployment graph exported by AMCT.

    Returns
    -------
    bool
        Whether it contains a fused quantized MatMul or separately quantized operands.
    """
    producers = {
        output: node.op_type for node in model.graph.node for output in node.output
    }
    return any(
        node.op_type in {"QuantBatchMatmulV3", "MatMulInteger", "QLinearMatMul"}
        or node.op_type == "MatMul"
        and all(
            producers.get(operand)
            in {"AscendQuant", "QuantizeLinear", "DequantizeLinear"}
            for operand in node.input
        )
        for node in model.graph.node
    )


def run_job(
    token: str, reports: Path, label: str, route: str, **payload: object
) -> dict[str, Any]:
    """Run a real job and retain its log even when it fails.

    Parameters
    ----------
    token
        Smoke account bearer token.
    reports
        Artifact directory.
    label
        Name for this stage's log.
    route
        Job submission endpoint.
    **payload
        JSON submission fields.

    Returns
    -------
    dict[str, Any]
        Completed job metadata.
    """
    job = json.loads(
        request(token, route, data=json.dumps(payload).encode(), status=202)
    )
    try:
        assert not job["simulated"], job
        return await_job(token, job, "succeeded", timeout=960)
    finally:
        save_log(token, job["id"], reports / f"{label}.log")


def compile_model(token: str, reports: Path, model_id: str, precision: str) -> None:
    """Compile the selected ONNX and verify its downloaded OM.

    Parameters
    ----------
    token
        Smoke account bearer token.
    reports
        Artifact directory.
    model_id
        Inspected source or deployment ONNX asset ID.
    precision
        Original or INT8 precision preset suffix.
    """
    result = run_job(
        token,
        reports,
        precision,
        "/v1/operations",
        operation="compile_om",
        input_id=model_id,
        preset=f"910b2-{precision}",
        shapes={str(index): shape for index, (_, shape) in enumerate(INPUTS)},
    )
    files = {item["kind"]: item for item in result["outputs"]}
    (reports / f"{precision}.om").write_bytes(download(token, files["om"]))
    (reports / f"{precision}.build.json").write_bytes(
        download(token, files["build_info"])
    )


def main() -> None:
    """Compile the float control and its AMCT deployment ONNX for Ascend910B2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    reports: Path = parser.parse_args().reports
    reports.mkdir(parents=True, exist_ok=True)
    token = os.environ["ATC_SMOKE_TOKEN_A"]
    model = attention_model().SerializeToString()
    (reports / "attention.onnx").write_bytes(model)
    uploaded = json.loads(
        request(
            token,
            "/v1/assets?filename=attention.onnx",
            data=model,
            media_type="application/octet-stream",
            status=201,
        )
    )
    model_id = uploaded["id"]
    run_job(
        token,
        reports,
        "inspect",
        "/v1/jobs",
        operation="inspect_onnx",
        input_id=model_id,
    )
    compile_model(token, reports, model_id, "origin")

    rng = np.random.default_rng(42)
    samples = []
    for index in range(4):
        batch = []
        for name, shape in INPUTS:
            sample = BytesIO()
            np.save(sample, rng.standard_normal(shape, dtype=np.float32))
            asset = json.loads(
                request(
                    token,
                    f"/v1/dataset-files?filename={name}-{index}.npy",
                    data=sample.getvalue(),
                    media_type="application/octet-stream",
                    status=201,
                )
            )
            batch.append(asset["id"])
        samples.append(batch)
    result = run_job(
        token,
        reports,
        "quantize",
        "/v1/operations",
        operation="quantize_onnx",
        input_id=model_id,
        preset="910b2-int8",
        samples=samples,
    )
    asset = next(item for item in result["outputs"] if item["kind"] == "quantized_onnx")
    quantized = download(token, asset)
    (reports / "attention.quantized.onnx").write_bytes(quantized)
    deployed = onnx.load_model_from_string(quantized)
    has_quantized_matmul = quantized_matmul(deployed)
    (reports / "quantization.json").write_text(
        json.dumps(
            {
                "quantized_matmul": has_quantized_matmul,
                "operators": [
                    {"name": node.name, "type": node.op_type, "domain": node.domain}
                    for node in deployed.graph.node
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    run_job(
        token,
        reports,
        "inspect-quantized",
        "/v1/jobs",
        operation="inspect_onnx",
        input_id=asset["id"],
    )
    compile_model(token, reports, asset["id"], "int8")
    assert has_quantized_matmul, (
        "AMCT exported no quantized MatMul. See quantization.json."
    )
    print("Compiled float and quantized attention MatMul for Ascend910B2.")


if __name__ == "__main__":
    main()
