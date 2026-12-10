import math
import zipfile

import pytest

from origami.public import harness, jmmlu, published
from origami.public.pins import DATASET_REVISIONS, revision
from origami.public.wikitext import Window, perplexity, windows

ARC_REV = DATASET_REVISIONS["allenai/ai2_arc"]


# --- WikiText windows -------------------------------------------------------------

def test_non_overlapping_windows_drop_the_partial_tail():
    ws = windows(10, context=4, stride=4)
    assert ws == [Window(0, 4, 1), Window(4, 8, 5)]
    assert sum(w.end - w.score_from for w in ws) == 6  # context - 1 scored per window


def test_strided_windows_score_each_token_once():
    ws = windows(10, context=4, stride=2)
    assert ws == [Window(0, 4, 1), Window(2, 6, 4), Window(4, 8, 6), Window(6, 10, 8)]
    scored = [i for w in ws for i in range(w.score_from, w.end)]
    assert scored == list(range(1, 10))
    # every later window keeps at least context - stride tokens of left context
    assert all(w.score_from - w.begin >= 2 for w in ws[1:])


def test_windows_exact_fit_and_too_short():
    assert windows(8, 4, 4) == [Window(0, 4, 1), Window(4, 8, 5)]
    assert windows(3, 4, 4) == []


@pytest.mark.parametrize("context,stride", [(1, 1), (4, 0), (4, 5)])
def test_windows_reject_bad_settings(context, stride):
    with pytest.raises(ValueError):
        windows(10, context, stride)


def test_perplexity():
    assert perplexity(2 * math.log(3.0), 2) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        perplexity(1.0, 0)


# --- JMMLU parsing ----------------------------------------------------------------

CSV = "﻿question,A,B,C,D,answer\n「{ }」に入るのは？,甲,乙,丙,丁,C\n\"a, b\",1,2,3,4,A\n"


def test_parse_csv_maps_letter_to_index_and_keeps_commas():
    docs = jmmlu.parse_csv(CSV, "japanese_history")
    assert docs[0] == {"subject": "japanese_history", "question": "「{ }」に入るのは？",
                       "choices": ["甲", "乙", "丙", "丁"], "answer": 2}
    assert docs[1]["question"] == "a, b" and docs[1]["answer"] == 0


@pytest.mark.parametrize("bad", [
    "q,A,B,C,D,answer\nx,1,2,3,4,A\n",          # wrong header
    "question,A,B,C,D,answer\nx,1,2,3,4,E\n",    # answer not A-D
    "question,A,B,C,D,answer\nx,1,2,3,4,\n",     # empty answer
    "question,A,B,C,D,answer\nx,1,,3,4,A\n",     # empty option
    "question,A,B,C,D,answer\nx,1,2,3,A\n",      # missing column
])
def test_parse_csv_rejects_malformed(bad):
    with pytest.raises(ValueError):
        jmmlu.parse_csv(bad, "s")


def test_read_archive_only_reads_test_csvs(tmp_path):
    path = tmp_path / "JMMLU.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("JMMLU/test/b_subject.csv", CSV)
        z.writestr("JMMLU/test/a_subject.csv", CSV)
        z.writestr("__MACOSX/JMMLU/test/._a_subject.csv", "junk")
        z.writestr("JMMLU/.DS_Store", "junk")
    docs = jmmlu.read_archive(path)
    assert [d["subject"] for d in docs] == ["a_subject"] * 2 + ["b_subject"] * 2


def test_read_archive_without_csvs_fails(tmp_path):
    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("README", "x")
    with pytest.raises(ValueError):
        jmmlu.read_archive(path)


def test_macro_accuracy_is_unweighted_over_subjects():
    samples = [{"doc": {"subject": "a"}, "acc": 1.0}, {"doc": {"subject": "a"}, "acc": 1.0},
               {"doc": {"subject": "a"}, "acc": 1.0}, {"doc": {"subject": "b"}, "acc": 0.0}]
    m = jmmlu.macro_accuracy(samples)
    assert m["macro_acc"] == 0.5 and m["n_subjects"] == 2 and m["per_subject"] == {"a": 1.0, "b": 0.0}


def test_jmmlu_task_config_is_pinned_zero_shot_letters():
    cfg = harness.pin(jmmlu.task_config())
    assert cfg["dataset_kwargs"]["revision"] == revision("nlp-waseda/JMMLU")
    assert cfg["doc_to_choice"] == ["A", "B", "C", "D"]


# --- lm-eval config pinning and result parsing -------------------------------------

def test_pin_adds_revision_and_keeps_other_kwargs():
    cfg = {"task": "x", "dataset_path": "allenai/ai2_arc", "dataset_kwargs": {"trust_remote_code": False}}
    pinned = harness.pin(cfg)
    assert pinned["dataset_kwargs"] == {"trust_remote_code": False, "revision": ARC_REV}
    assert "revision" not in (cfg["dataset_kwargs"])  # input not mutated


def test_pin_unknown_dataset_fails():
    with pytest.raises(KeyError):
        harness.pin({"task": "x", "dataset_path": "someone/unpinned"})


def _out(rev=ARC_REV, n_shot=0, metrics=("acc", "acc_norm")):
    res = {"alias": "arc_easy"}
    for m, v in zip(metrics, (0.6, 0.55)):
        res[f"{m},none"], res[f"{m}_stderr,none"] = v, 0.01
    return {
        "results": {"arc_easy": res},
        "configs": {"arc_easy": {"dataset_path": "allenai/ai2_arc", "dataset_name": "ARC-Easy",
                                 "dataset_kwargs": {"revision": rev}}},
        "n-shot": {"arc_easy": n_shot},
        "n-samples": {"arc_easy": {"original": 2376, "effective": 100}},
        "versions": {"arc_easy": 1.0},
    }


def test_summarize_reads_scores_shots_and_revision():
    rows = harness.summarize(_out())
    r = rows["arc_easy"]
    assert r["metrics"]["acc"] == {"value": 0.6, "stderr": 0.01}
    assert r["metrics"]["acc_norm"]["value"] == 0.55
    assert (r["n_shot"], r["n_samples"], r["n_samples_total"], r["revision"]) == (0, 100, 2376, ARC_REV)


@pytest.mark.parametrize("kwargs", [{"rev": "main"}, {"rev": None}, {"n_shot": 5}, {"metrics": ("acc",)}])
def test_summarize_rejects_unpinned_wrong_shot_or_missing_metric(kwargs):
    with pytest.raises(ValueError):
        harness.summarize(_out(**kwargs))


def test_sample_rows_keep_logliks_in_doc_order():
    samples = [
        {"doc_id": 1, "target": 0, "filtered_resps": [(-1.0, False), (-2.0, False)], "acc": 1.0},
        {"doc_id": 0, "target": 1, "filtered_resps": [(-3.0, False), (-0.5, True)], "acc": 1.0, "acc_norm": 0.0},
    ]
    rows = harness.sample_rows(samples)
    assert rows[0] == {"doc_id": 0, "target": 1, "loglik": [-3.0, -0.5], "acc": 1.0, "acc_norm": 0.0}
    assert rows[1]["doc_id"] == 1 and "acc_norm" not in rows[1]


# --- comparison with published numbers -------------------------------------------

def test_closest_metric_picks_nearest_and_signs_gap():
    task = {"metrics": {"acc": {"value": 0.40}, "acc_norm": {"value": 0.47}}}
    name, gap = published.closest_metric(task, 41.0)
    assert name == "acc" and gap == pytest.approx(-1.0)


def test_every_published_entry_has_a_source_url():
    for key, ref in published.PUBLISHED.items():
        assert ref["source"].startswith("https://"), key


def test_jmmlu_reference_is_swallow_v1_five_shot():
    ref = published.PUBLISHED["jmmlu"]
    assert ref["value"] == 37.3 and ref["n_shot"] == 5
    assert "leaderboard-v1/Qwen_Qwen3-0.6B-Base" in ref["source"] and "about.en.html#jmmlu" in ref["source"]
