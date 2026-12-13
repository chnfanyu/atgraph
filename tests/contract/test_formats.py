"""The file formats that are part of the public interface: their names, and what a manifest may hold."""

import json

from atgraph import execution, manifest
from atgraph.verification import run as verification


def test_format_names():
    assert manifest.FORMAT == "atgraph-run-manifest-v1"
    assert manifest.NAME == "run_manifest.json"
    assert verification.FORMAT == "atgraph-verify-report-v1"
    assert verification.NAME == "verify_report.json"


def test_levels():
    assert execution.LEVELS == ("off", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6")
    assert execution.DEFAULT_LEVEL == "stage3"
    assert verification.LEVELS == ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6")
    assert verification.WORLD_LEVELS == ("stage5", "stage6")
    assert verification.DEFAULT_LEVELS == ("stage1", "stage2", "stage3", "stage4")


def test_the_default_plan_depends_on_the_households_only():
    assert execution.default_shards(1) == 1
    assert execution.default_shards(24_061) == 4
    assert execution.default_shards(51_919) == 8
    assert execution.default_shards(6_637) == 1 and execution.default_shards(6_638) == 2


def test_a_manifest_names_files_without_their_directories(tmp_path):
    directory = tmp_path / "some" / "where" / "configs"
    directory.mkdir(parents=True)
    (directory / "settings.yaml").write_text("models: []\n")
    (directory / "sub").mkdir()
    (directory / "sub" / "spec.csv").write_text("a,b\n")
    record = manifest.directory_record(directory)
    assert record["directory"] == "configs" and record["files"] == 2
    files = manifest.files_record([directory / "settings.yaml"])
    assert list(files) == ["settings.yaml"]
    text = json.dumps([record, files])
    assert str(tmp_path) not in text and "/some/where" not in text


def test_a_directory_record_follows_the_content(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory in (a, b):
        directory.mkdir()
        (directory / "x.csv").write_text("1\n")
    assert manifest.directory_record(a)["sha256"] == manifest.directory_record(b)["sha256"]
    (b / "x.csv").write_text("2\n")
    assert manifest.directory_record(a)["sha256"] != manifest.directory_record(b)["sha256"]


def test_matrix_files_are_named_by_their_content(tmp_path):
    import numpy as np
    import openmatrix as omx

    def write(path, values):
        with omx.open_file(str(path), "w") as store:
            store["TRIPS"] = values
            store.create_mapping("zone_id", np.array([101, 102]))

    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    write(tmp_path / "a.omx", values)
    write(tmp_path / "b.omx", values)
    write(tmp_path / "c.omx", values + 1e-12)
    a, b, c = (manifest.file_record(tmp_path / name) for name in ("a.omx", "b.omx", "c.omx"))
    assert "sha256" not in a
    assert a["content_sha256"] == b["content_sha256"] != c["content_sha256"]


def test_the_verdict_of_a_verification():
    passed, failed = {"verdict": "PASS"}, {"verdict": "FAIL"}
    caught, missed = {"caught": True}, {"caught": False}
    assert verification.verdict([passed, passed], [caught, caught]) == "PASS"
    assert verification.verdict([passed, failed], [caught]) == "FAIL"
    assert verification.verdict([passed, passed], [caught, missed]) == "INVALID"
    assert verification.verdict([failed], [missed]) == "INVALID"
    assert verification.verdict([], [caught]) == "FAIL"
