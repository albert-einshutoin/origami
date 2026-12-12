from origami.dtype_bench import schedule
from origami.h2stats import CONFIRMED, INCONCLUSIVE, REJECTED, is_stable, overall, spread, verdict


def test_schedule_alternates_dtype_and_length_order():
    plan = schedule(["fp32", "bf16"], [128, 512], 4)
    assert len(plan) == 16
    firsts = [plan[i * 4][1:] for i in range(4)]
    assert firsts == [("fp32", 128), ("bf16", 128), ("fp32", 512), ("bf16", 512)]
    for d in ("fp32", "bf16"):
        for p in (128, 512):
            assert sum(1 for _, dd, pp in plan if (dd, pp) == (d, p)) == 4


def test_spread_quartiles():
    s = spread([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (s["median"], s["q1"], s["q3"], s["iqr"], s["min"], s["max"]) == (3.0, 2.0, 4.0, 2.0, 1.0, 5.0)


def test_verdict_rule():
    fp32 = [5.0, 5.1, 5.2, 5.0, 5.1, 5.2, 5.0, 5.1]
    slower = [x * 1.5 for x in fp32]
    faster = [x * 0.7 for x in fp32]
    assert verdict(fp32, slower, 0.05, 0.03)["verdict"] == CONFIRMED
    assert verdict(fp32, faster, 0.05, 0.03)["verdict"] == REJECTED
    assert verdict(fp32, [x * 1.02 for x in fp32], 0.05, 0.03)["verdict"] == INCONCLUSIVE
    overlapping = [4.0, 9.0, 4.0, 9.0, 4.0, 9.0, 4.0, 9.0]  # median up, IQRs overlap
    assert verdict(fp32, overlapping, 0.05, 0.03)["verdict"] == INCONCLUSIVE


def test_unstable_cell_is_inconclusive():
    drifting = [5.0] * 4 + [8.0] * 6
    assert not is_stable(drifting, 0.03)
    assert verdict([5.0] * 10, drifting, 0.05, 0.03)["verdict"] == INCONCLUSIVE


def test_overall_needs_agreement():
    assert overall({128: CONFIRMED, 512: CONFIRMED}) == CONFIRMED
    assert overall({128: REJECTED, 512: REJECTED}) == REJECTED
    assert overall({128: INCONCLUSIVE, 512: INCONCLUSIVE}) == INCONCLUSIVE
    assert overall({128: REJECTED, 512: CONFIRMED}).startswith("length-dependent")
