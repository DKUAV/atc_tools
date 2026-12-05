"""Persist submission revisions and publish complete delivery archives."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from tempfile import NamedTemporaryFile
from typing import Annotated
from uuid import UUID
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from atc_service.config import Settings
from atc_service.sessions import BrowserSession
from atc_service.store import CPP_SOURCE_EXTENSIONS, ResourceError, Row, Store
from atc_tools.submission_data import AcceptancePolicy, Task
from atc_tools.submission_workflow import STAGES

ContactField = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
INPUTS = {
    "model": "model.onnx",
    "source": "algorithm.cpp",
    "dataset": "dataset.zip",
    "calibration": "calibration.zip",
    "validation": "validation.zip",
}


class SubmissionRequest(BaseModel):
    """Inputs for one immutable algorithm revision."""

    model_config = ConfigDict(extra="forbid")
    submission_id: UUID
    revision_of: UUID | None = None
    model: UUID
    source: UUID
    dataset: UUID | None = None
    calibration: UUID | None = None
    validation: UUID | None = None
    algorithm_name: ContactField
    algorithm_version: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
        ]
        | None
    ) = None
    group: ContactField
    contact_name: ContactField
    contact_details: ContactField
    shapes: dict[str, list[Annotated[int, Field(gt=0)]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_datasets(self) -> SubmissionRequest:
        """Require the complete dataset format for this submission.

        Returns
        -------
        SubmissionRequest
            Request with either the original archive or two split uploads.

        Raises
        ------
        ValueError
            If both formats are present or a split is missing or duplicated.
        """
        if self.dataset is not None:
            if self.calibration is not None or self.validation is not None:
                raise ValueError(
                    "Use either the combined dataset or the two split ZIPs."
                )
        elif self.calibration is None or self.validation is None:
            raise ValueError("Upload both a calibration ZIP and a validation ZIP.")
        elif self.calibration == self.validation:
            raise ValueError("Calibration and validation require separate ZIP uploads.")
        return self


def submission_files(settings: Settings, request: Row) -> dict[str, Path]:
    """Resolve the immutable revision uploads to their delivery filenames.

    Parameters
    ----------
    settings : Settings
        Service configuration holding the managed asset directory.
    request : Row
        Stored submission request with normalized upload identifiers.

    Returns
    -------
    dict[str, Path]
        Canonical filenames mapped to the registered files.
    """
    return {
        (
            "process.cc"
            if purpose == "source" and request.get("processing_api") == 2
            else name
        ): settings.data_dir / "assets" / request[purpose]
        for purpose, name in INPUTS.items()
        if request.get(purpose) is not None
    }


def submission_sdk_digest(settings: Settings) -> str | None:
    """Read the digest stamped into the installed submission SDK.

    Parameters
    ----------
    settings
        Service configuration containing the submission root filesystem.

    Returns
    -------
    str or None
        Archive SHA-256, or None for a root without an SDK digest.
    """
    root = settings.submission_rootfs
    if root is None:
        return None
    try:
        return (root / "opt/aip/sdk.sha256").read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None


class Submissions:
    """Keep submission transitions and account ownership in the service database."""

    def __init__(self, store: Store) -> None:
        """Use the current service connection and deployment settings."""
        self.store = store
        self.settings = store.settings

    def available(self) -> bool:
        """Return whether all deployment prerequisites are configured."""
        settings = self.settings
        return bool(
            settings.submission_rootfs
            and settings.submission_policy
            and settings.submission_archive
            and (
                settings.simulate_compile
                or (
                    settings.ascend_device is not None
                    and set(settings.amct_targets) == {"910B2", "310B4"}
                )
            )
        )

    def enqueue(self, session: BrowserSession, body: SubmissionRequest) -> Row:
        """Validate owned inputs and queue the fixed workflow with a policy snapshot."""
        if not self.available():
            raise ResourceError(503, "The submission workbench is not configured.")
        policy_path = self.settings.submission_policy
        assert policy_path is not None
        try:
            policies = TypeAdapter(dict[Task, AcceptancePolicy]).validate_json(
                policy_path.read_bytes()
            )
        except (OSError, ValueError) as error:
            raise ResourceError(
                503, "The submission acceptance policy is unavailable."
            ) from error
        if not policies:
            raise ResourceError(
                503, "Configure at least one submission acceptance policy."
            )
        payload = body.model_dump(mode="json")
        request = {
            **payload,
            "policies": {
                name: policy.model_dump() for name, policy in policies.items()
            },
            "image": self.settings.runtime,
            "simulated": self.settings.simulate_compile,
            "aip_revision": os.getenv("ATC_SUBMISSION_AIP_REVISION", ""),
            "aip_sdk_sha256": submission_sdk_digest(self.settings),
        }
        store = self.store
        with store.connect(write=True) as db:
            store._require_live_session(db, session.owner, session.id)
            existing = db.execute(
                "SELECT * FROM submissions WHERE id = ? AND owner = ?",
                (body.submission_id, session.owner),
            ).fetchone()
            if existing is not None:
                if any(
                    existing["request"].get(key) != value
                    for key, value in payload.items()
                ):
                    raise ResourceError(
                        409, "This submission ID already has different inputs."
                    )
                return existing
            heartbeat = db.execute(
                "SELECT checks FROM worker_status WHERE julianday(heartbeat_at) > julianday('now','-20 seconds')"
            ).fetchone()
            if heartbeat is not None and not heartbeat["checks"].get(
                "submission_sandbox"
            ):
                raise ResourceError(
                    503,
                    "The worker's submission sandbox did not pass its readiness check.",
                )
            if db.execute(
                "SELECT 1 FROM submissions WHERE id = ?", (body.submission_id,)
            ).fetchone():
                raise ResourceError(409, "This submission ID is unavailable.")
            self._require_capacity(db, session.owner)
            input_ids: dict[str, UUID] = {
                purpose: identifier
                for purpose in INPUTS
                if (identifier := getattr(body, purpose)) is not None
            }
            for purpose, identifier in input_ids.items():
                kind = "onnx" if purpose == "model" else "dataset"
                row = store._require_asset(
                    db, session.owner, session.id, identifier, [kind]
                )
                extensions = (
                    CPP_SOURCE_EXTENSIONS
                    if purpose == "source"
                    else (Path(INPUTS[purpose]).suffix,)
                )
                if Path(row["filename"]).suffix.lower() not in extensions:
                    raise ResourceError(422, f"Invalid file type for {purpose}.")
                if purpose == "source":
                    request["processing_api"] = (
                        2 if Path(row["filename"]).name.lower() == "process.cc" else 1
                    )
                if purpose == "model" and not row["validated"]:
                    raise ResourceError(
                        409, "Run a successful ONNX inspection before submitting."
                    )
            series = body.submission_id
            revision = 1
            if body.revision_of:
                reference = db.execute(
                    "SELECT series FROM submissions WHERE id = ? AND owner = ?",
                    (body.revision_of, session.owner),
                ).fetchone()
                if reference is None:
                    raise ResourceError(404, "Submission revision not found.")
                series = reference["series"]
                latest = db.execute(
                    "SELECT max(revision) AS revision FROM submissions WHERE series = ?",
                    (series,),
                ).fetchone()
                assert latest is not None
                revision = latest["revision"] + 1
            queued = db.execute(
                "INSERT INTO submissions (id,series,revision,owner,request) VALUES (?,?,?,?,?) RETURNING *",
                (
                    body.submission_id,
                    series,
                    revision,
                    session.owner,
                    json.dumps(request),
                ),
            ).fetchone()
            db.executemany(
                "INSERT INTO submission_inputs (submission_id,purpose,asset_id) VALUES (?,?,?)",
                [
                    (body.submission_id, purpose, identifier)
                    for purpose, identifier in input_ids.items()
                ],
            )
            assert queued is not None
            return queued

    def _require_capacity(self, db: Connection, owner: str) -> None:
        """Apply the pending submission quota inside the write transaction."""
        pending = db.execute(
            "SELECT count(*) AS n FROM submissions WHERE owner = ? AND state IN ('queued','running')",
            (owner,),
        ).fetchone()
        if pending is not None and pending["n"] >= self.settings.max_pending_jobs:
            raise ResourceError(429, "Account pending submission limit reached.")

    def get(self, owner: str, identifier: UUID) -> Row:
        """Read one revision owned by the caller or released to a collector."""
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM submissions WHERE id = ? AND (owner = ? OR (? AND state = 'archived'))",
                (identifier, owner, owner in self.settings.submission_collectors),
            ).fetchone()
        if row is None:
            raise ResourceError(404, "Submission revision not found.")
        return row

    def history(self, owner: str) -> list[Row]:
        """Read the account's latest revisions for the submission workbench."""
        with self.store.connect() as db:
            return db.execute(
                "SELECT * FROM submissions WHERE owner = ? OR (? AND state = 'archived') "
                "ORDER BY created_at DESC, revision DESC LIMIT 50",
                (owner, owner in self.settings.submission_collectors),
            ).fetchall()

    def retry(self, owner: str, identifier: UUID) -> Row:
        """Requeue a recoverable failure with the saved files and policy."""
        if not self.available():
            raise ResourceError(503, "The submission workbench is not configured.")
        with self.store.connect(write=True) as db:
            self._require_capacity(db, owner)
            row = db.execute(
                "UPDATE submissions SET state = 'queued', error = NULL "
                "WHERE id = ? AND owner = ? AND state = 'failed' RETURNING *",
                (identifier, owner),
            ).fetchone()
        if row is None:
            raise ResourceError(409, "This submission has no recoverable failure.")
        return row

    def claim(self) -> Row | None:
        """Reserve the oldest queued revision for the shared device worker."""
        with self.store.connect(write=True) as db:
            return db.execute(
                "UPDATE submissions SET state = 'running' WHERE id = "
                "(SELECT id FROM submissions WHERE state = 'queued' ORDER BY created_at, id LIMIT 1) RETURNING *"
            ).fetchone()

    def progress(
        self,
        identifier: UUID,
        stages: Row,
        state: str = "running",
        *,
        agreement: Row | None = None,
        error: str | None = None,
    ) -> None:
        """Persist the latest trusted stage snapshot and optional agreement."""
        with self.store.connect(write=True) as db:
            db.execute(
                "UPDATE submissions SET state = ?, stages = ?, agreement = COALESCE(?,agreement), error = ? "
                "WHERE id = ? AND state = 'running'",
                (
                    state,
                    json.dumps(stages),
                    json.dumps(agreement) if agreement is not None else None,
                    error,
                    identifier,
                ),
            )

    def recover(self) -> None:
        """Make revisions interrupted by a scheduler restart retryable."""
        with self.store.connect(write=True) as db:
            db.execute(
                "UPDATE submissions SET state = 'failed', error = 'Interrupted by scheduler restart.' "
                "WHERE state = 'running'"
            )

    def archive_path(self, row: Row) -> Path:
        """Resolve the stable, deterministic archive path of one revision."""
        root = self.settings.submission_archive
        if root is None:
            raise ResourceError(503, "The submission archive is not configured.")
        return root / str(row["series"]) / f"revision-{row['revision']}.zip"

    def describe(self, row: Row, viewer: str) -> Row:
        """Expose stage state, results and a stable authorized download route."""
        return {
            **{
                key: row[key]
                for key in (
                    "id",
                    "series",
                    "revision",
                    "state",
                    "created_at",
                    "error",
                    "agreement",
                )
            },
            "algorithm_name": row["request"]["algorithm_name"],
            "algorithm_version": row["request"].get("algorithm_version"),
            "simulated": row["request"]["simulated"],
            "editable": viewer == row["owner"],
            "stages": [
                {"name": name, "state": "pending", **row["stages"].get(name, {})}
                for name in STAGES
            ],
            "archive": f"/web/api/submissions/{row['id']}/archive"
            if row["state"] == "archived"
            else None,
        }


def publish_archive(
    settings: Settings, destination: Path, row: Row, work: Path
) -> None:
    """Publish an archive containing only known files through atomic replacement."""
    request = row["request"]
    if request["simulated"]:
        raise ValueError("Simulated results cannot be published as delivery archives.")
    if destination.is_file():
        try:
            with ZipFile(destination) as existing:
                manifest = json.loads(existing.read("manifest.json"))
                valid = (
                    manifest["submission_id"] == str(row["id"])
                    and manifest["revision"] == row["revision"]
                    and existing.testzip() is None
                )
        except (BadZipFile, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "The existing archive is incomplete or damaged."
            ) from error
        if not valid:
            raise ValueError("The existing archive does not match this revision.")
        return
    stages = work / "stages"
    files = submission_files(settings, request)
    for precision in ("fp16", "int8"):
        for target in ("910B2", "310B4"):
            files[f"models/{target}-{precision}.om"] = (
                stages / f"{precision}_compile/{target}.om"
            )
        files[f"profiling/{precision}-910B2.zip"] = (
            stages / f"profile/{precision}-910B2.zip"
        )
    files.update(
        {
            "reports/model.json": stages / "intake/model.json",
            "reports/agreement.json": stages / "compare/agreement.json",
            "reports/runtime.json": stages / "profile/runtime.json",
        }
    )
    if any(
        not path.is_file() or path.is_symlink() or path.stat().st_size == 0
        for path in files.values()
    ):
        raise ValueError("An expected submission artifact is missing or invalid.")
    toolchain = json.loads(files["reports/runtime.json"].read_text(encoding="utf-8"))
    metadata = "".join(
        f"{key}: {json.dumps(request[key], ensure_ascii=False)}\n"
        for key in (
            "algorithm_name",
            "algorithm_version",
            "group",
            "contact_name",
            "contact_details",
        )
        if key != "algorithm_version" or request.get(key) is not None
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=".publishing-", delete=False
        ) as output:
            temporary = Path(output.name)
            with ZipFile(output, "w", compression=ZIP_STORED) as archive:
                archive.writestr("submission.yaml", metadata)
                checksums = {"submission.yaml": sha256(metadata).hexdigest()}
                for name, path in files.items():
                    digest = sha256()
                    with (
                        path.open("rb") as source,
                        archive.open(name, "w", force_zip64=True) as member,
                    ):
                        while chunk := source.read(1024 * 1024):
                            digest.update(chunk)
                            member.write(chunk)
                    checksums[name] = digest.hexdigest()
                archive.writestr(
                    "manifest.json",
                    json.dumps(
                        {
                            "submission_id": str(row["id"]),
                            "revision": row["revision"],
                            "toolchain": toolchain,
                            "files": checksums,
                        },
                        indent=2,
                    ),
                )
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
