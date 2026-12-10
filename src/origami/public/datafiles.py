"""Load public-benchmark data only from files proven to belong to the pinned commit.

``datasets.load_dataset(repo, revision=...)`` can fall back to whatever it cached for the
repo when offline, whatever revision was asked for. Here every file is fetched with
``hf_hub_download(revision=<pinned sha>)`` -- which only resolves the snapshot stored under
that exact commit, online or off -- and its bytes must hash to the sha256 pinned in
``origami.public.pins``. Any other outcome raises.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from origami.public import pins
from origami.public.pins import PinnedFile

CHUNK = 1 << 20


class PinMismatch(RuntimeError):
    """A dataset file does not match its pin."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def check(path: Path, pinned: PinnedFile) -> Path:
    got = sha256(path)
    if got != pinned.sha256:
        raise PinMismatch(f"{path}: sha256 {got} != pinned {pinned.sha256} for {pinned.path}")
    return path


def fetch(repo: str, pinned: PinnedFile) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        local = hf_hub_download(repo, pinned.path, repo_type="dataset", revision=pins.revision(repo))
    except Exception as e:  # offline miss, unknown revision, network error
        raise PinMismatch(f"{repo}@{pins.revision(repo)}:{pinned.path} unavailable: {e}") from e
    return check(Path(local), pinned)


def check_revision(repo: str, requested: str | None) -> None:
    if requested is not None and requested != pins.revision(repo):
        raise PinMismatch(f"{repo}: asked for revision {requested!r}, pinned is {pins.revision(repo)!r}")


def load_splits(repo: str, config: str | None, revision: str | None = None, **_metadata):
    """DatasetDict of every pinned split; usable as an lm-eval ``custom_dataset`` hook."""
    from datasets import load_dataset

    check_revision(repo, revision)
    paths = {split: str(fetch(repo, f)) for split, f in pins.files(repo, config).items()}
    return load_dataset("parquet", data_files=paths)


def manifest(repo: str, config: str | None) -> dict:
    """What was verified, for the results file."""
    return {"revision": pins.revision(repo),
            "files": {s: {"path": f.path, "sha256": f.sha256} for s, f in pins.files(repo, config).items()}}
