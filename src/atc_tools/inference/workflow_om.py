"""Run prepared workflow samples with the vendor AIS Bench Python environment."""

from __future__ import annotations

import argparse
from ctypes import CDLL, POINTER, c_int32, pointer
from pathlib import Path

from atc_tools.inference.ais_bench import create_session, describe_inputs
from atc_tools.model.tensor_io import load_tensor, save_outputs


def _user_device_id(physical_id: int) -> int:
    """Map a physical NPU ID to the device ID expected by AIS Bench.

    Parameters
    ----------
    physical_id
        Host device ID assigned to the workflow.

    Returns
    -------
    int
        CANN user device ID in the inference process.

    Raises
    ------
    ValueError
        The physical ID is outside the range of the CANN API.
    RuntimeError
        The CANN library cannot map the selected physical device.

    Notes
    -----
    The CANN 8.5 API returns the user device ID despite its historical name.
    """
    if not 0 <= physical_id < 2**31:
        raise ValueError("The physical NPU ID is outside the CANN device ID range.")
    try:
        lookup = CDLL("libascendcl.so").aclrtGetLogicDevIdByPhyDevId
    except (AttributeError, OSError) as error:
        raise RuntimeError(
            f"Cannot load the CANN device mapping API: {error}"
        ) from error
    lookup.argtypes = [c_int32, POINTER(c_int32)]
    lookup.restype = c_int32
    device = c_int32(-1)
    status = lookup(physical_id, pointer(device))
    if status != 0 or device.value < 0:
        raise RuntimeError(
            f"Cannot map physical NPU {physical_id} to a CANN device ID "
            f"(ACL status {status})."
        )
    return device.value


def main() -> int:
    """Run all prepared samples on the assigned NPU.

    Returns
    -------
    int
        Zero after all samples are processed.

    Raises
    ------
    ValueError
        Prepared inputs or OM outputs do not match the runtime metadata.
    RuntimeError
        The assigned NPU cannot be mapped or opened.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("outputs", type=Path, nargs="?")
    parser.add_argument("--physical-device", type=int)
    args = parser.parse_args()
    device = 0
    if args.physical_device is not None:
        device = _user_device_id(args.physical_device)
        print(
            f"Using physical NPU {args.physical_device} (CANN device {device}).",
            flush=True,
        )
    session = create_session(args.model, device)
    try:
        tensors = describe_inputs(session)
        names = [desc.name for desc in session.get_outputs()]
        for directory in sorted(args.samples.iterdir()):
            if len(list(directory.glob("*.npy"))) != len(tensors):
                raise ValueError("Prepared sample and OM input counts differ.")
            arrays = [
                load_tensor(directory / f"input_{index}.npy", tensor)
                for index, tensor in enumerate(tensors)
            ]
            outputs = session.infer(arrays, mode="static")
            if args.outputs is not None:
                save_outputs(
                    args.outputs / directory.name,
                    dict(zip(names, outputs, strict=True)),
                )
    finally:
        session.free_resource()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
