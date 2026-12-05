"""Exercise durable revisions, policy snapshots, and delivery publication."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from atc_service.config import Settings
from atc_service.sessions import (
    BrowserSession,
    close_session,
    open_session,
    read_session,
    set_browser_password,
)
from atc_service.store import FileRecord, ResourceError, Store
from atc_service.submissions import (
    INPUTS,
    SubmissionRequest,
    Submissions,
    publish_archive,
)


def _login(store: Store, account: str) -> BrowserSession:
    """Provision and authenticate a browser account against the local database."""
    set_browser_password(store, account, "local-test-password")
    return read_session(store, open_session(store, account, "local-test-password", ""))


def test_v1_database_upgrade_keeps_existing_accounts(tmp_path: Path) -> None:
    """Add submission tables without replacing existing account records."""
    settings = Settings(data_dir=tmp_path, runtime="local-test")
    with closing(sqlite3.connect(tmp_path / "service.sqlite3")) as database:
        database.executescript(
            files("atc_service").joinpath("001_initial.sql").read_text(encoding="utf-8")
        )
        database.execute("INSERT INTO accounts (username) VALUES ('existing')")
        database.execute("PRAGMA user_version = 1")
        database.commit()
    store = Store(settings)
    store.migrate()
    with store.connect() as database:
        assert database.execute("SELECT username FROM accounts").fetchone() == {
            "username": "existing"
        }
        assert database.execute("PRAGMA user_version").fetchone() == {"user_version": 3}
    assert Submissions(store).history("existing") == []


@pytest.mark.parametrize(
    ("split", "source"),
    [(False, "algorithm.cpp"), (True, "algorithm.CC"), (True, "process.cc")],
    ids=["combined", "split", "process-v2"],
)
def test_revision_lifecycle_and_archive(
    tmp_path: Path, split: bool, source: str
) -> None:
    """Keep inputs across logout, snapshot the policy, and publish a complete ZIP."""
    policy = tmp_path / "policy.json"
    policy.write_text('{"classification": {"threshold": 0.9}}', encoding="utf-8")
    settings = Settings(
        data_dir=tmp_path / "data",
        runtime="local-test",
        ascend_devices=(0,),
        amct_targets=("910B2", "310B4"),
        submission_rootfs=tmp_path / "rootfs",
        submission_policy=policy,
        submission_archive=tmp_path / "delivery",
        submission_collectors=("collector",),
    )
    v2 = source == "process.cc"
    if v2:
        sdk = tmp_path / "rootfs/opt/aip"
        sdk.mkdir(parents=True)
        (sdk / "sdk.sha256").write_text("a" * 64 + "\n", encoding="ascii")
    store = Store(settings)
    if split:
        store.migrate()
    else:
        settings.data_dir.mkdir()
        with closing(sqlite3.connect(settings.data_dir / "service.sqlite3")) as db:
            for name in ("001_initial.sql", "002_submissions.sql"):
                db.executescript(
                    files("atc_service").joinpath(name).read_text(encoding="utf-8")
                )
            db.execute("PRAGMA user_version = 2")
            db.commit()
    assets = settings.data_dir / "assets"
    assets.mkdir()
    service = Submissions(store)
    alice, bob, collector = (
        _login(store, name) for name in ("alice", "bob", "collector")
    )
    uploaded = {}
    purposes = (
        ("model", "source", "calibration", "validation")
        if split
        else ("model", "source", "dataset")
    )
    for purpose in purposes:
        filename = source if purpose == "source" else INPUTS[purpose]
        identifier = uuid4()
        payload = INPUTS[purpose].encode()
        (assets / str(identifier)).write_bytes(payload)
        store.add_asset(
            alice.owner,
            FileRecord(
                identifier,
                "onnx" if purpose == "model" else "dataset",
                filename,
                len(payload),
                sha256(payload).hexdigest(),
            ),
            alice.id,
        )
        uploaded[purpose] = identifier
    with store.connect(write=True) as db:
        db.execute("UPDATE assets SET validated = 1 WHERE id = ?", (uploaded["model"],))
    body = SubmissionRequest.model_validate(
        {
            "submission_id": uuid4(),
            **uploaded,
            "algorithm_name": "sample",
            **({"algorithm_version": " 001.02 "} if split else {}),
            "group": "lab",
            "contact_name": "owner",
            "contact_details": "001-234",
        }
    )
    with pytest.raises(ResourceError):
        service.enqueue(bob, body)
    row = service.enqueue(alice, body)
    assert row["request"]["processing_api"] == (2 if v2 else 1)
    assert row["request"]["aip_sdk_sha256"] == ("a" * 64 if v2 else None)
    if split:
        assert service.describe(row, alice.owner)["algorithm_version"] == "001.02"
        with pytest.raises(ResourceError, match="different inputs"):
            service.enqueue(alice, body.model_copy(update={"algorithm_version": "v2"}))
        request = body.model_dump()
        for override in (
            {"calibration": None},
            {"validation": None},
            {"dataset": uuid4()},
            {"validation": body.calibration},
        ):
            with pytest.raises(ValidationError):
                SubmissionRequest.model_validate({**request, **override})
    else:
        with store.connect(write=True) as db:
            db.execute(
                "UPDATE submissions SET request = json_remove(request, '$.calibration', '$.validation', '$.algorithm_version') WHERE id = ?",
                (row["id"],),
            )
        store.migrate()
        row = service.get(alice.owner, row["id"])
        assert service.describe(row, alice.owner)["algorithm_version"] is None
    assert service.enqueue(alice, body)["id"] == row["id"]
    next_row = service.enqueue(
        alice,
        body.model_copy(
            update={"submission_id": UUID(int=2**128 - 1), "revision_of": row["id"]}
        ),
    )
    assert next_row["series"] == row["series"] and next_row["revision"] == 2
    close_session(store, alice)
    store.clear_browser_files()
    assert all((assets / str(identifier)).is_file() for identifier in uploaded.values())
    with pytest.raises(ResourceError):
        service.get(bob.owner, row["id"])
    with pytest.raises(ResourceError):
        service.get(collector.owner, row["id"])
    policy.write_text('{"classification": {"threshold": 1.0}}', encoding="utf-8")
    claimed = service.claim()
    assert claimed is not None and claimed["id"] == row["id"]
    assert claimed["request"]["policies"]["classification"]["threshold"] == 0.9
    service.progress(row["id"], {}, "failed", error="temporary tool error")
    assert service.retry(alice.owner, row["id"])["state"] == "queued"
    assert service.claim() is not None
    work = tmp_path / "work"
    for name in (
        "intake/model.json",
        "compare/agreement.json",
        "profile/runtime.json",
        "profile/fp16-910B2.zip",
        "profile/int8-910B2.zip",
        "fp16_compile/910B2.om",
        "fp16_compile/310B4.om",
        "int8_compile/910B2.om",
        "int8_compile/310B4.om",
    ):
        artifact = work / "stages" / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(
            b'{"image":"local-test"}'
            if name.endswith("runtime.json")
            else name.encode()
        )
    destination = service.archive_path(row)
    publish_archive(settings, destination, row, work)
    publish_archive(settings, destination, row, work)
    with ZipFile(destination) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["toolchain"]["image"] == "local-test"
        assert {name for name in archive.namelist() if name.endswith(".om")} == {
            "models/910B2-fp16.om",
            "models/310B4-fp16.om",
            "models/910B2-int8.om",
            "models/310B4-int8.om",
        }
        for purpose in purposes:
            filename = "process.cc" if v2 and purpose == "source" else INPUTS[purpose]
            assert archive.read(filename) == INPUTS[purpose].encode()
        for purpose in {"dataset", "calibration", "validation"} - set(purposes):
            assert INPUTS[purpose] not in manifest["files"]
        metadata = archive.read("submission.yaml")
        assert b'contact_details: "001-234"' in metadata
        if split:
            assert b'algorithm_version: "001.02"' in metadata
        else:
            assert b"algorithm_version:" not in metadata
        for name, digest in manifest["files"].items():
            assert sha256(archive.read(name)).hexdigest() == digest
    service.progress(row["id"], {}, "archived", agreement={"passed": True})
    assert service.get(collector.owner, row["id"])["state"] == "archived"
    renewed = read_session(
        store, open_session(store, alice.owner, "local-test-password", "")
    )
    assert service.get(renewed.owner, row["id"])["state"] == "archived"
