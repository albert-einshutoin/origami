"""Exact Hugging Face dataset commits used for every public-benchmark number.

Each value is the dataset repo's commit SHA (``/api/datasets/<repo>`` ``sha``) read on
2026-12-10. lm-eval tasks get it as ``dataset_kwargs.revision``; WikiText-2 and JMMLU
are loaded with it directly.
"""

from __future__ import annotations

DATASET_REVISIONS: dict[str, str] = {
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "baber/piqa": "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
    "allenai/winogrande": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "nlp-waseda/JMMLU": "3637b25e444ccfdcde4d23a783cbe8e674faa01b",
}



def revision(repo: str) -> str:
    try:
        return DATASET_REVISIONS[repo]
    except KeyError:
        raise KeyError(f"dataset {repo!r} has no pinned revision in origami.public.pins") from None
