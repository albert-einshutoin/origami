"""Exact Hugging Face dataset commits, and the files read at each, for every public number.

Each revision is the dataset repo's commit SHA (``/api/datasets/<repo>`` ``sha``) read on
2026-12-10. Each file's sha256 is its Git LFS oid at that commit
(``list_repo_tree(..., revision=<sha>)``), checked against the downloaded bytes on the same
day. Loaders fetch files by (revision, path) and refuse any file whose bytes do not hash
to the value pinned here, so a cached copy of another commit cannot stand in silently.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PinnedFile:
    path: str  # path inside the dataset repo
    sha256: str  # Git LFS oid at the pinned revision


@dataclass(frozen=True)
class DatasetPin:
    revision: str
    # config name (None for single-config repos) -> split -> file
    configs: dict[str | None, dict[str, PinnedFile]]


def _f(path: str, sha256: str) -> PinnedFile:
    return PinnedFile(path, sha256)


PINS: dict[str, DatasetPin] = {
    "allenai/ai2_arc": DatasetPin("210d026faf9955653af8916fad021475a3f00453", {
        "ARC-Easy": {
            "train": _f("ARC-Easy/train-00000-of-00001.parquet", "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"),
            "validation": _f("ARC-Easy/validation-00000-of-00001.parquet", "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74"),
            "test": _f("ARC-Easy/test-00000-of-00001.parquet", "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"),
        },
        "ARC-Challenge": {
            "train": _f("ARC-Challenge/train-00000-of-00001.parquet", "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"),
            "validation": _f("ARC-Challenge/validation-00000-of-00001.parquet", "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"),
            "test": _f("ARC-Challenge/test-00000-of-00001.parquet", "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
        },
    }),
    "Rowan/hellaswag": DatasetPin("218ec52e09a7e7462a5400043bb9a69a41d06b76", {
        None: {
            "train": _f("data/train-00000-of-00001.parquet", "cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02"),
            "validation": _f("data/validation-00000-of-00001.parquet", "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"),
            "test": _f("data/test-00000-of-00001.parquet", "e572fd5579bd1768b1985f47234f8bbe29247aca200a778b635bffc637714a41"),
        },
    }),
    "baber/piqa": DatasetPin("142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", {
        None: {
            "train": _f("piqa_train.parquet", "3114602b31fa724309a6c493cc86368c4eab7ab6e79e285056fd5ce3b60ddf02"),
            "validation": _f("piqa_validation.parquet", "2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3"),
            "test": _f("piqa_test.parquet", "037e4175b967f4082e45a5ccf5c9d31ca3fd73030804aa7d4db0f7ca1fcd9b34"),
        },
    }),
    "allenai/winogrande": DatasetPin("01e74176c63542e6b0bcb004dcdea22d94fb67b5", {
        "winogrande_xl": {
            "train": _f("winogrande_xl/train-00000-of-00001.parquet", "5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399"),
            "validation": _f("winogrande_xl/validation-00000-of-00001.parquet", "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1"),
            "test": _f("winogrande_xl/test-00000-of-00001.parquet", "100885ec03a67f318d50f8a485cb7e55c9ed88fcefbc565c2907fc98de7f8444"),
        },
    }),
    "Salesforce/wikitext": DatasetPin("b08601e04326c79dfdd32d625aee71d232d685c3", {
        "wikitext-2-raw-v1": {
            "test": _f("wikitext-2-raw-v1/test-00000-of-00001.parquet", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
        },
    }),
    "nlp-waseda/JMMLU": DatasetPin("3637b25e444ccfdcde4d23a783cbe8e674faa01b", {
        None: {"test": _f("JMMLU.zip", "3ba7d912943ede44fb7ec06aa1df067ac6bee157e65c5588736b9b983f0e684d")},
    }),
}

DATASET_REVISIONS: dict[str, str] = {repo: p.revision for repo, p in PINS.items()}


def revision(repo: str) -> str:
    try:
        return PINS[repo].revision
    except KeyError:
        raise KeyError(f"dataset {repo!r} has no pinned revision in origami.public.pins") from None


def files(repo: str, config: str | None) -> dict[str, PinnedFile]:
    revision(repo)  # same error for an unknown repo
    try:
        return PINS[repo].configs[config]
    except KeyError:
        raise KeyError(f"dataset {repo!r} config {config!r} has no pinned files") from None
