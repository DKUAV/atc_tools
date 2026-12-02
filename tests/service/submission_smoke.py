"""Run an authenticated submission through the deployed simulated workbench."""

import json
import os
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np
from browser_smoke import Browser
from onnx import TensorProto, helper


def main() -> None:
    """Verify upload, model inspection, real callbacks and simulated acceptance."""
    browser, outsider = Browser(), Browser()
    browser.login(os.environ["ATC_SMOKE_USER_A"], os.environ["ATC_SMOKE_PASSWORD_A"])
    outsider.login(os.environ["ATC_SMOKE_USER_B"], os.environ["ATC_SMOKE_PASSWORD_B"])
    headers = {"X-ATC-CSRF": browser.csrf, "Content-Type": "application/octet-stream"}
    assert b'id="submission-form"' in browser.call("/")
    session = json.loads(browser.call("/web/api/session"))
    assert session["submission_enabled"] and session["submission_simulated"]
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["pixels"], ["scores"])],
            "delivery-smoke",
            [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    inspection = json.loads(
        browser.call(
            "/web/api/models?filename=submission.onnx",
            202,
            model.SerializeToString(),
            headers,
        )
    )
    browser.wait(inspection)
    source = json.loads(
        browser.call(
            "/web/api/submission-files/source?filename=algorithm.cpp",
            201,
            Path(__file__).with_name("submission_fixture.cpp").read_bytes(),
            headers,
        )
    )
    dataset = BytesIO()
    ok, image = cv2.imencode(".png", np.asarray([[[0, 0, 255]]], dtype=np.uint8))
    assert ok
    with ZipFile(dataset, "w") as archive:
        archive.writestr("dataset.json", '{"version":1,"task":"classification"}')
        for split in ("calibration", "validation"):
            sample: dict[str, object] = {"inputs": {"pixels": "image.png"}}
            if split == "validation":
                sample["expected"] = {"class_id": 1}
            archive.writestr(f"{split}/001/sample.json", json.dumps(sample))
            archive.writestr(f"{split}/001/image.png", image.tobytes())
    uploaded = json.loads(
        browser.call(
            "/web/api/submission-files/dataset?filename=dataset.zip",
            201,
            dataset.getvalue(),
            headers,
        )
    )
    body = {
        "submission_id": str(uuid4()),
        "model": inspection["input_id"],
        "source": source["id"],
        "dataset": uploaded["id"],
        "algorithm_name": "Submission smoke",
        "group": "Smoke",
        "contact_name": "Test",
        "contact_details": "0001",
    }
    post_headers = {**headers, "Content-Type": "application/json"}
    submitted = json.loads(
        browser.call(
            "/web/api/submissions", 202, json.dumps(body).encode(), post_headers
        )
    )
    path = "/web/api/submissions/" + submitted["id"]
    outsider.call(path, 404)
    browser.call("/web/api/logout", 204, b"", post_headers)
    browser.login(os.environ["ATC_SMOKE_USER_A"], os.environ["ATC_SMOKE_PASSWORD_A"])
    deadline = monotonic() + 180
    while monotonic() < deadline:
        result = json.loads(browser.call(path))
        if result["state"] not in {"queued", "running"}:
            if result["state"] == "failed":
                print(browser.call(path + "/log").decode(errors="replace"))
            assert result["state"] == "verified", result
            assert result["agreement"]["means"] == {
                "onnx": 1.0,
                "fp16_run": 1.0,
                "int8_run": 1.0,
            }
            assert result["archive"] is None
            browser.call(path + "/archive", 404)
            return
        sleep(0.5)
    raise AssertionError("Submission did not complete before the smoke deadline.")


if __name__ == "__main__":
    main()
