import gguf
import numpy as np
import pytest

from origami import r01

# Qwen3-0.6B: 151,936 x 1,024 vocabulary matrix; 596,049,920 params with one copy (tied),
# 751,632,384 with token_embd and output.weight both stored (untied).
TIED = r01.VocabShape(151_936, 1_024, 596_049_920, ("token_embd.weight",))
UNTIED = r01.VocabShape(151_936, 1_024, 751_632_384, ("token_embd.weight", "output.weight"))


def test_q1c_arithmetic_is_reproduced():
    r48 = r01.params_removed(TIED, 48_000)
    assert r48.removed_params == 106_430_464
    assert round(100 * r48.removed_frac, 6) == 17.855965 and not r48.meets_target
    r47 = r01.params_removed(TIED, 47_161)
    assert round(100 * r47.removed_frac, 6) == 18.000103 and r47.meets_target
    assert round(100 * r01.params_removed(TIED, 47_162).removed_frac, 6) == 17.999931
    assert r01.largest_vocab_reaching(TIED) == 47_161


def test_untied_counts_both_matrices():
    r = r01.params_removed(UNTIED, 47_161)
    assert r.removed_params == 2 * (151_936 - 47_161) * 1_024
    assert r01.params_removed(UNTIED, r01.largest_vocab_reaching(UNTIED)).meets_target
    assert not r01.params_removed(UNTIED, r01.largest_vocab_reaching(UNTIED) + 1).meets_target


def test_params_removed_rejects_bad_sizes():
    for n in (0, 151_937):
        with pytest.raises(ValueError):
            r01.params_removed(TIED, n)


def test_prompt_tokens_change():
    assert r01.prompt_tokens_change([10, 20], [11, 22]) == pytest.approx(0.10)
    with pytest.raises(ValueError):
        r01.prompt_tokens_change([1], [1, 2])


def test_seen_set():
    assert r01.seen_token_ids([5, 3, 5, 9, 3]) == [3, 5, 9]


# cut / fill: ids 0-1 are bytes "a", "b"; 2 = "ab"; 3 = "abb" (needs "ab"); 4 = "bb"; 5 = "ba"; 6 = control
CF_TOKENS = ["a", "b", "ab", "abb", "bb", "ba", "<|c|>"]
CF_TYPES = [1, 1, 1, 1, 1, 1, 3]
CF_MERGES = ["a b", "ab b", "b b", "b a"]


def test_merge_parents_and_ancestors():
    parents = r01.merge_parents(CF_TOKENS, CF_MERGES)
    assert parents == {2: (0, 1), 3: (2, 1), 4: (1, 1), 5: (1, 0)}
    assert r01.ancestors(3, parents) == {0, 1, 2}
    assert r01.ancestors(0, parents) == set()
    with pytest.raises(ValueError, match="more than one merge"):
        r01.merge_parents(["a", "b", "ab", "x"], ["a b", "a b"])


def test_seen_order_ties_by_old_id_and_fill_order():
    counts = [9, 0, 4, 7, 4, 0, 0]
    assert r01.seen_order(counts) == [0, 3, 2, 4]
    assert r01.fill_order(counts, CF_TYPES) == [1, 5]


def test_cut_fill_adds_units_skips_what_does_not_fit_then_fills():
    parents = r01.merge_parents(CF_TOKENS, CF_MERGES)
    start = {0, 1, 6}
    # "abb" first: its unit {abb, ab} fits in 5; then "bb" does not fit (one slot is 5 - 5 = 0)
    out = r01.cut_fill(5, start, seen=[3, 4], fill=[5], parents=parents)
    assert out["kept"] == [0, 1, 2, 3, 6] and out["shortfall"] == 0
    assert out["added"]["walk"] == [3] and out["via_ancestor"]["walk"] == {2}
    # room for one more after "bb": the unit for "abb" (2 tokens) no longer fits and is skipped, fill adds "ba"
    out = r01.cut_fill(5, start, seen=[4, 3], fill=[5], parents=parents)
    assert out["kept"] == [0, 1, 4, 5, 6]
    assert out["skipped"]["walk"] == 1 and out["added"]["fill"] == [5]


def test_cut_fill_reports_shortfall_and_nests():
    parents = r01.merge_parents(CF_TOKENS, CF_MERGES)
    short = r01.cut_fill(7, {0, 1, 6}, seen=[4], fill=[5], parents=parents)
    assert short["shortfall"] == 2 and len(short["kept"]) == 5
    small = r01.cut_fill(4, {0, 1, 6}, seen=[3, 4], fill=[5], parents=parents)
    assert small["kept"] == [0, 1, 4, 6]  # "abb" needs 2 slots, only 1 left
    big = r01.cut_fill(6, set(small["kept"]), seen=[3, 4], fill=[5], parents=parents)
    assert set(small["kept"]) <= set(big["kept"]) and big["kept"] == [0, 1, 2, 3, 4, 6]
    with pytest.raises(ValueError):
        r01.cut_fill(2, {0, 1, 6}, seen=[], fill=[], parents=parents)


def test_always_kept_on_the_registered_shape():
    alpha = sorted(r01.byte_level_alphabet())
    tokens = alpha + ["ab", "<|endoftext|>", *r01.TEMPLATE_TOKENS, "[PAD0]"]
    types = [1] * 256 + [1, 3] + [4] * 6 + [5]
    kept = r01.always_kept(tokens, types)
    assert len(kept) == 256 + 1 + 6 and 256 not in kept and len(tokens) - 1 not in kept
    with pytest.raises(ValueError):
        r01.always_kept(tokens[:-2] + ["<x>", "[PAD0]"], types)


def test_byte_alphabet_has_256_symbols():
    alpha = r01.byte_level_alphabet()
    assert len(alpha) == 256 and "Ġ" in alpha and "a" in alpha


# tiny vocabulary: two byte tokens, one merge result, one control token
TOKENS = ["a", "b", "ab", "<|c|>"]
TYPES = [1, 1, 1, 3]
MERGES = ["a b"]


def test_check_kept_reports_without_fixing():
    full = r01.check_kept(TOKENS, TYPES, MERGES, [0, 1, 2, 3])
    assert full == {"missing_byte_tokens": [], "missing_control_ids": [], "unreachable_kept_ids": []}
    rep = r01.check_kept(TOKENS, TYPES, MERGES, [0, 2])
    assert rep["missing_byte_tokens"] == ["b"]
    assert rep["missing_control_ids"] == [3]
    assert rep["unreachable_kept_ids"] == [2]  # "ab" needs "b"
    with pytest.raises(ValueError):
        r01.check_kept(TOKENS, TYPES, MERGES, [0, 0])


def test_remap_keeps_order_and_only_closed_merges():
    old_to_new, merges = r01.remap(TOKENS, MERGES, [3, 0, 1, 2])
    assert old_to_new == {3: 0, 0: 1, 1: 2, 2: 3}
    assert merges == ["a b"]
    assert r01.remap(TOKENS, MERGES, [0, 1, 3])[1] == []


G_TOKENS = ["a", "b", "ab", "<|c|>", "c", "bc"]
G_TYPES = [1, 1, 1, 3, 1, 1]
G_MERGES = ["a b", "b c"]


def _tiny_gguf(path, tied):
    w = gguf.GGUFWriter(str(path), arch="qwen3")
    w.add_tokenizer_model("gpt2")
    w.add_token_list(G_TOKENS)
    w.add_token_types(G_TYPES)
    w.add_token_merges(G_MERGES)
    w.add_eos_token_id(3)
    emb = np.arange(6 * 2, dtype=np.float32).reshape(6, 2)
    w.add_tensor("token_embd.weight", emb)
    if not tied:
        w.add_tensor("output.weight", emb + 100)
    w.add_tensor("output_norm.weight", np.ones(2, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return emb


@pytest.mark.parametrize("tied", [True, False])
def test_write_reduced_on_tiny_gguf(tmp_path, tied):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    emb = _tiny_gguf(src, tied)
    kept = [3, 0, 1, 2]
    info = r01.write_reduced(src, dst, kept)
    r = gguf.GGUFReader(str(dst))
    assert r.fields["tokenizer.ggml.tokens"].contents() == ["<|c|>", "a", "b", "ab"]
    assert r.fields["tokenizer.ggml.token_type"].contents() == [3, 1, 1, 1]
    assert r.fields["tokenizer.ggml.merges"].contents() == ["a b"]
    assert r.fields["tokenizer.ggml.eos_token_id"].contents() == 0
    t = {x.name: x for x in r.tensors}
    assert np.array_equal(np.asarray(t["token_embd.weight"].data), emb[kept])
    assert ("output.weight" in t) == (not tied)
    if not tied:
        assert np.array_equal(np.asarray(t["output.weight"].data), emb[kept] + 100)
    n_mats = 1 if tied else 2
    assert info["removal"]["removed_params"] == 2 * 2 * n_mats
    assert info["merges_kept"] == 1 and info["merges_before"] == 2


def test_write_reduced_refuses_to_drop_a_special_id(tmp_path):
    src = tmp_path / "src.gguf"
    _tiny_gguf(src, True)
    with pytest.raises(ValueError, match="eos"):
        r01.write_reduced(src, tmp_path / "dst.gguf", [0, 1, 2, 4])
