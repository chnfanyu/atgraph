"""What a completed run leaves behind, and how the run's stages are named."""

from atgraph import execution


def test_the_large_working_files_go_and_the_records_stay(tmp_path):
    work = tmp_path / "atgraph"
    for name in (
        "shards/shard_01/a0/state.json",
        "expect/region/tables_stage3.npz",
        "expect/shards/shard_01/SHARD.json",
    ):
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    (work / "expect/shards/shard_01/tables_stage3.npz").write_text("x")
    (work / "expect/shards/shard_01/stops_stage3.npy").write_text("x")
    (work / "PLAN.json").write_text("{}")
    execution.remove_states(work)
    left = sorted(p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file())
    assert left == ["PLAN.json", "expect/shards/shard_01/SHARD.json"]
    execution.remove_states(work)  # nothing left to remove is not an error


def test_every_level_has_its_stages_and_ends_with_the_outputs():
    for level in execution.LEVELS:
        stages = execution.stages(level)
        phases = [phase for keys, _ in stages for phase in keys]
        assert phases[:4] == ["a0", "s", "w", "a"] and phases[-1] == "outputs"
        assert len(phases) == len(set(phases))
    assert len(execution.stages("off")) == 6
    assert len(execution.stages("stage1")) == 6
    assert len(execution.stages("stage3")) == 5


def test_the_cache_follows_the_skim_files(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    skims = tmp_path / "skims.omx"
    skims.write_bytes(b"1234")
    first = execution.default_cache([skims])
    assert first.parent == tmp_path / "cache" / "atgraph"
    assert execution.default_cache([skims]) == first
    skims.write_bytes(b"12345")
    assert execution.default_cache([skims]) != first
