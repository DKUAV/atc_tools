"""Validate submission datasets and compare predictions to golden outputs."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from stat import S_IFMT, S_IFREG
from typing import Annotated, Literal, cast
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Task = Literal[
    "classification", "detection", "semantic_segmentation", "instance_segmentation"
]
ClassId = Annotated[int, Field(ge=0, le=2**63 - 1)]
Rate = Annotated[float, Field(ge=0, le=1)]
Box = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Image = NDArray[np.uint8]
Mask = NDArray[np.uint8] | NDArray[np.uint16]


class DatasetInfo(BaseModel):
    """Identify the version, task type, and optional output class labels."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1, 2]
    task: Task
    classes: dict[ClassId, str] = Field(default_factory=dict)


class Geometry(BaseModel):
    """Describe one reference detection or instance in the dataset's coordinates."""

    model_config = ConfigDict(extra="forbid")
    class_id: ClassId
    box_xyxy: Box | None = None
    mask_file: str | None = None
    score: Rate | None = None


class Expected(BaseModel):
    """Describe golden outputs inline or reference a sample-local mask file."""

    model_config = ConfigDict(extra="forbid")
    class_id: ClassId | None = None
    objects: list[Geometry] | None = Field(default=None, max_length=512)
    mask_file: str | None = None
    annotations_file: str | None = None


class SampleInfo(BaseModel):
    """Map the model's inputs to a sample's files."""

    model_config = ConfigDict(extra="forbid")
    inputs: dict[str, str]
    expected: Expected | None = None


class AcceptancePolicy(BaseModel):
    """Store one immutable task-specific agreement policy."""

    model_config = ConfigDict(extra="forbid")
    threshold: Rate
    match_iou: Annotated[float, Field(gt=0, le=1)] = 0.5


@dataclass(frozen=True)
class Object:
    """One expected or predicted detection or segmentation instance."""

    class_id: int
    box: Box | None = None
    mask: Mask | None = None


@dataclass(frozen=True)
class Result:
    """Decoded task result used by the evaluator."""

    class_id: int | None = None
    objects: tuple[Object, ...] = ()
    mask: Mask | None = None


class Dataset:
    """Read a bounded, named sample tree without extracting archive entries."""

    def __init__(
        self, archive: ZipFile, limit: int, *, validation: ZipFile | None = None
    ) -> None:
        """Index the ZIP after validating entry paths and uncompressed limits.

        Parameters
        ----------
        archive : ZipFile
            Open combined archive, or calibration archive when validation is supplied.
        limit : int
            Total expanded byte budget shared by both input sets.
        validation : ZipFile or None, optional
            Open validation archive containing the task description and golden data.

        Raises
        ------
        ValueError
            If any archive contains invalid paths, samples, or metadata.
        """
        sources: tuple[tuple[str | None, ZipFile], ...] = (
            ((None, archive),)
            if validation is None
            else (("calibration", archive), ("validation", validation))
        )
        members = [
            (split, source, info)
            for split, source in sources
            for info in source.infolist()
        ]
        if len(members) > 8192 or sum(info.file_size for _, _, info in members) > limit:
            raise ValueError("Dataset exceeds the file-count or expanded-size limit.")
        self.files: dict[str, tuple[ZipFile, ZipInfo]] = {}
        seen: set[str] = set()
        self.samples: dict[str, list[str]] = {"calibration": [], "validation": []}
        for split, source, info in members:
            name = info.filename.removesuffix("/")
            path = PurePosixPath(name)
            mode = S_IFMT(info.external_attr >> 16)
            if (
                name in seen
                or name != path.as_posix()
                or not path.parts
                or path.is_absolute()
                or any(
                    part in {"..", "."} or any(c in part for c in "\\:\0")
                    for part in path.parts
                )
                or info.flag_bits & 1
                or (not info.is_dir() and mode not in {0, S_IFREG})
            ):
                raise ValueError(f"Invalid dataset member {name!r}.")
            if (
                split is not None
                and path.parts[0] != split
                and not (split == "validation" and name == "dataset.json")
            ):
                raise ValueError(f"Unexpected member {name!r} in the {split} ZIP.")
            seen.add(name)
            if info.is_dir():
                continue
            self.files[name] = (source, info)
            if name == "dataset.json":
                continue
            if (
                len(path.parts) != 3
                or path.parts[0] not in self.samples
                or not re.fullmatch(r"[0-9]{1,16}", path.parts[1])
            ):
                raise ValueError(f"Unexpected dataset member {name!r}.")
            if path.name == "sample.json":
                self.samples[path.parts[0]].append(path.parts[1])
        for names in self.samples.values():
            if not 1 <= len(names) <= 128 or len(set(map(int, names))) != len(names):
                raise ValueError("Each dataset split needs 1 to 128 unique sample IDs.")
            names.sort(key=int)
        if any(
            name != "dataset.json"
            and "/".join(PurePosixPath(name).parts[:2]) + "/sample.json"
            not in self.files
            for name in self.files
        ):
            raise ValueError("Each sample directory needs a sample.json file.")
        self.info = DatasetInfo.model_validate_json(self.read("dataset.json", 65536))

    def read(self, name: str, limit: int = 64 * 1024**2) -> bytes:
        """Read one indexed file within its individual expanded-size limit."""
        member = self.files.get(name)
        if member is None or member[1].file_size > limit:
            raise ValueError(f"Missing or oversized dataset file {name!r}.")
        archive, info = member
        return archive.read(info)

    def sample(self, split: str, name: str, inputs: set[str]) -> SampleInfo:
        """Validate the sample's named inputs and required golden declaration."""
        prefix = f"{split}/{name}"
        info = SampleInfo.model_validate_json(self.read(f"{prefix}/sample.json", 65536))
        if set(info.inputs) != inputs or (info.expected is not None) != (
            split == "validation"
        ):
            raise ValueError(f"Invalid inputs or golden declaration for {prefix}.")
        for filename in info.inputs.values():
            if (
                not filename.lower().endswith((".png", ".jpg", ".jpeg"))
                or self.member(prefix, filename) not in self.files
            ):
                raise ValueError(f"Invalid image reference for {prefix}.")
        return info

    @staticmethod
    def member(prefix: str, name: str) -> str:
        """Resolve a file by its plain name within the current sample."""
        if (
            not name
            or name in {".", "..", "sample.json"}
            or any(c in name for c in "/\\:\0")
        ):
            raise ValueError(f"Invalid sample-local file reference {name!r}.")
        return f"{prefix}/{name}"

    def image(self, prefix: str, name: str) -> Image:
        """Decode BGR for V2 callbacks and RGB for legacy callbacks."""
        member = self.member(prefix, name)
        decoded = _decode_bgr_image(self.read(member), member)
        if self.info.version == 2:
            return decoded
        return cast(Image, cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))

    def golden(self, sample: str, expected: Expected) -> Result:
        """Load the approved task representation from validation-only inputs."""
        prefix = f"validation/{sample}"
        if (
            expected.model_fields_set == {"annotations_file"}
            and expected.annotations_file
        ):
            if self.info.task != "instance_segmentation":
                raise ValueError("Only instance segmentation uses an annotation file.")
            expected = Expected.model_validate_json(
                self.read(self.member(prefix, expected.annotations_file), 262144)
            )
        return decode_result(
            self.info.task,
            expected,
            lambda name, binary: decode_mask(
                self.read(self.member(prefix, name)), binary
            ),
        )


def decode_rgb_image(data: bytes, name: str) -> Image:
    """Decode one packed RGB image for the legacy C++ contract.

    Parameters
    ----------
    data
        Encoded image bytes.
    name
        Image filename used in diagnostics.

    Returns
    -------
    Image
        Interleaved RGB uint8 image at the decoded dimensions.

    Raises
    ------
    ValueError
        The image cannot be decoded or exceeds the pixel limit.
    """
    return cast(Image, cv2.cvtColor(_decode_bgr_image(data, name), cv2.COLOR_BGR2RGB))


def _decode_bgr_image(data: bytes, name: str) -> Image:
    """Decode one BGR uint8 callback input without applying EXIF orientation.

    Parameters
    ----------
    data
        Encoded image bytes.
    name
        Image filename used in diagnostics.

    Returns
    -------
    Image
        Interleaved BGR image at the decoded dimensions.

    Raises
    ------
    ValueError
        The image cannot be decoded or exceeds the pixel limit.
    """
    try:
        decoded = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
    except cv2.error as error:
        raise ValueError(f"Invalid or oversized image {name}.") from error
    if decoded is None or decoded.shape[0] * decoded.shape[1] > 16_777_216:
        raise ValueError(f"Invalid or oversized image {name}.")
    return cast(Image, decoded)


def decode_mask(data: bytes, binary: bool) -> Mask:
    """Decode an integer grayscale PNG and check its sample mask type."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 29:
        raise ValueError("Expected a PNG mask.")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if not width or not height or width * height > 16_777_216:
        raise ValueError("Mask dimensions exceed the limit.")
    array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 2 or array.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected a one-channel integer mask.")
    if binary and (array.dtype != np.uint8 or not np.isin(array, [0, 1]).all()):
        raise ValueError("Instance masks must contain only uint8 zero or one.")
    return cast(Mask, array)


def decode_result(
    task: Task, expected: Expected, load_mask: Callable[[str, bool], Mask]
) -> Result:
    """Convert dataset or sandbox metadata to one typed task result."""
    fields = expected.model_fields_set
    if (
        task == "classification"
        and fields == {"class_id"}
        and expected.class_id is not None
    ):
        return Result(class_id=expected.class_id)
    if (
        task == "semantic_segmentation"
        and fields == {"mask_file"}
        and expected.mask_file
    ):
        return Result(mask=load_mask(expected.mask_file, False))
    if (
        task in {"detection", "instance_segmentation"}
        and fields == {"objects"}
        and expected.objects is not None
    ):
        objects = []
        for entry in expected.objects:
            box = entry.box_xyxy
            if task == "detection" and box is not None and not entry.mask_file:
                if min(box[:2]) < 0 or box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError("Detection bounding box has invalid coordinates.")
                objects.append(Object(entry.class_id, box=box))
            elif task == "instance_segmentation" and entry.mask_file and box is None:
                objects.append(
                    Object(entry.class_id, mask=load_mask(entry.mask_file, True))
                )
            else:
                raise ValueError("Object fields do not match the declared task type.")
        return Result(objects=tuple(objects))
    raise ValueError(f"Result does not match the declared {task} task.")


def _box_iou(left: Box, right: Box) -> float:
    """Compute intersection over union for two nonempty pixel-coordinate boxes."""
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (
        right[3] - right[1]
    )
    return overlap / (area - overlap)


def _mask_iou(left: Mask, right: Mask) -> float:
    """Compute binary mask overlap at the comparison resolution."""
    if left.shape != right.shape:
        raise ValueError("Prediction mask dimensions differ from golden.")
    union = int(np.count_nonzero(left | right))
    return int(np.count_nonzero(left & right)) / union if union else 1.0


def _object_iou(left: Object, right: Object) -> float:
    """Compare objects of the same class in one matching coordinate space."""
    if left.class_id != right.class_id:
        return 0.0
    if left.box is not None and right.box is not None:
        return _box_iou(left.box, right.box)
    if left.mask is not None and right.mask is not None:
        return _mask_iou(left.mask, right.mask)
    raise ValueError("Cannot match different result geometries.")


def agreement(
    task: Task, golden: Result, prediction: Result, match_iou: float
) -> float:
    """Score one sample with class accuracy, semantic mIoU, or object agreement."""
    if task == "classification":
        return float(golden.class_id == prediction.class_id)
    if task == "semantic_segmentation":
        left, right = golden.mask, prediction.mask
        if left is None or right is None or left.shape != right.shape:
            raise ValueError("Prediction mask dimensions differ from golden.")
        left_flat = left.ravel().astype(np.int64)
        right_flat = right.ravel().astype(np.int64)
        identical = left_flat == right_flat
        left_counts = np.bincount(left_flat, minlength=65536)
        right_counts = np.bincount(right_flat, minlength=65536)
        intersections = np.bincount(left_flat[identical], minlength=65536)
        unions = left_counts + right_counts - intersections
        present = unions > 0
        return float(np.mean(intersections[present] / unions[present]))
    left_objects, right_objects = golden.objects, prediction.objects
    candidates = []
    for i, left_object in enumerate(left_objects):
        for j, right_object in enumerate(right_objects):
            overlap = _object_iou(left_object, right_object)
            if overlap >= match_iou:
                candidates.append((-overlap, i, j))
    matched_left: set[int] = set()
    matched_right: set[int] = set()
    for _, i, j in sorted(candidates):
        if i not in matched_left and j not in matched_right:
            matched_left.add(i)
            matched_right.add(j)
    matched = len(matched_left)
    total = len(left_objects) + len(right_objects) - matched
    return matched / total if total else 1.0
