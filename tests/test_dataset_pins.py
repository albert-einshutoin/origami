import pytest

from origami.public import datafiles, harness, pins
from origami.public.pins import PinnedFile


def test_check_rejects_bytes_that_do_not_match_the_pin(tmp_path):
    f = tmp_path / "test-00000-of-00001.parquet"
    f.write_bytes(b"not the pinned file")
    with pytest.raises(datafiles.PinMismatch, match="sha256"):
        datafiles.check(f, PinnedFile("x.parquet", "a" * 64))


def test_check_accepts_matching_bytes(tmp_path):
    f = tmp_path / "ok.bin"
    f.write_bytes(b"abc")
    pinned = PinnedFile("ok.bin", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert datafiles.check(f, pinned) == f


def test_requested_revision_must_equal_the_pin():
    repo = "allenai/ai2_arc"
    datafiles.check_revision(repo, pins.revision(repo))
    datafiles.check_revision(repo, None)
    with pytest.raises(datafiles.PinMismatch, match="pinned"):
        datafiles.check_revision(repo, "main")


def test_every_pin_is_a_full_sha_with_sha256_files():
    for repo, p in pins.PINS.items():
        assert len(p.revision) == 40 and int(p.revision, 16) >= 0, repo
        for splits in p.configs.values():
            for f in splits.values():
                assert len(f.sha256) == 64 and int(f.sha256, 16) >= 0, (repo, f.path)


def test_files_for_unknown_config_fails():
    with pytest.raises(KeyError, match="no pinned files"):
        pins.files("allenai/ai2_arc", "ARC-Hard")


def test_stock_tasks_load_through_pinned_files():
    from lm_eval.tasks import TaskManager

    for spec in harness.task_specs(list(harness.STOCK_TASKS), TaskManager()):
        hook = spec["custom_dataset"]
        assert hook.func is datafiles.load_splits
        repo, config = hook.args
        assert spec["dataset_path"] == repo and spec.get("dataset_name") == config
        pins.files(repo, config)  # every stock task's config has pinned files
        assert spec["dataset_kwargs"]["revision"] == pins.revision(repo)
