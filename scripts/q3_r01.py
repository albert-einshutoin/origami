"""Q3 / R01 kill test: build the reduced-vocabulary GGUF for one arm, or print the plan (--dry-run).

Usage:
    python scripts/q3_r01.py --base BASE.gguf --arm {32000,47161} --dry-run
    python scripts/q3_r01.py --base BASE.gguf --arm 47161 --keep-ids KEEP.txt --out OUT.gguf

BASE is E01's untied BF16 or Q2's tied BF16; the owner chooses, this script does not. KEEP.txt holds one
old token id per line, in the order of the new ids. How that list is chosen is not fixed by the
pre-registration (see ``origami.r01``), so the script never builds it. --dry-run reads only the GGUF header
and prints the plan and the arithmetic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from origami import r01

Q1C_CHECKS = (48_000, 47_161, 47_162)  # Q1(c): 17.855965 %, 18.000103 %, 17.999931 % on the tied file


def plan(base: Path, arm: int) -> dict:
    import gguf

    reader = gguf.GGUFReader(str(base))
    shape = r01.shape_of(reader)
    return {
        "base": base.name,
        "shape": shape.__dict__,
        "arm": arm,
        "arm_removal": r01.params_removed(shape, arm).__dict__,
        "q1c_reference": {n: round(100 * r01.params_removed(shape, n).removed_frac, 6) for n in Q1C_CHECKS},
        "largest_vocab_reaching_18pct": r01.largest_vocab_reaching(shape),
        "rule": {
            "selection": "tokens seen in a JA+EN corpus; embedding and tied head remapped; no training",
            "pass": f">= {r01.TARGET_REMOVED:.0%} of params removed, Gate 2 met, "
                    f"own-eval prompt tokens up <= {r01.PROMPT_TOKENS_UP_MAX:.0%}",
            "open": ["corpus (source, revision, hash, JA/EN mix)",
                     "rule that cuts or fills the seen set to the arm size",
                     "tokens always kept (256 byte tokens, control tokens) and whether they count in the arm",
                     "own-eval prompt set and counting for the <= 5 % rule (eval or eval v2; chat template or raw)",
                     "base file (untied E01 BF16 vs tied Q2 BF16), which also sets the removal denominator"],
        },
        "steps": ["read KEEP ids (arm size, distinct, in range)", "check_kept: byte tokens, control ids, merge reachability",
                  "write_reduced: subset vocab rows of " + ", ".join(shape.vocab_tensors) + "; tokens, types, merges, special ids remapped",
                  "then Q4_K_M quantize, Gate 2 and the prompt-token count (separate, not in this script)"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--arm", type=int, choices=r01.ARMS, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-ids", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    info = plan(args.base, args.arm)
    if args.dry_run:
        print(json.dumps(info, indent=2))
        return
    if not (args.keep_ids and args.out):
        raise SystemExit("--keep-ids and --out are required unless --dry-run")
    kept = [int(x) for x in args.keep_ids.read_text(encoding="utf-8").split()]
    if len(kept) != args.arm:
        raise SystemExit(f"{len(kept)} kept ids, arm is {args.arm}")
    import gguf

    reader = gguf.GGUFReader(str(args.base))
    report = r01.check_kept(reader.fields["tokenizer.ggml.tokens"].contents(),
                            reader.fields["tokenizer.ggml.token_type"].contents(),
                            reader.fields["tokenizer.ggml.merges"].contents(), kept)
    if any(report.values()):
        raise SystemExit("kept list leaves tokens out: " + json.dumps({k: v[:10] for k, v in report.items()}))
    del reader
    print(json.dumps(r01.write_reduced(args.base, args.out, kept), indent=2))


if __name__ == "__main__":
    main()
