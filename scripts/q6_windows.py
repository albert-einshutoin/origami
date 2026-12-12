"""Q6 windows: cut chunks 41-80 of the E01 WikiText-2 test text at a token boundary (vocabulary only).

Registered in ``docs/experiment-log.md`` ("Q6 pre-registration"). No model weights are used: ``llama-tok`` loads
the vocabulary of the E01 BF16 GGUF only, and tokenizes exactly as ``llama-score`` does (``add_special`` false,
``parse_special`` false, the same pinned libllama).

Procedure:
  1. Read the E01 text and check its sha256.
  2. Tokenize it; the tokens are those QR's ``ppl`` job scores (windows of 2,048, stride 2,048, no BOS).
  3. Check that the tokens' raw bytes, concatenated, equal the text's UTF-8 bytes.
  4. Chunks 41-80 are tokens [40 * 2048, 80 * 2048). The cut text is the bytes those tokens cover.
  5. Check that the cut text is valid UTF-8 and that tokenizing it alone gives exactly those 81,920 tokens.
Writes the cut text and a JSON record (offsets, counts, sha256). Exits non-zero if any check fails.

Usage: python scripts/q6_windows.py TEXT GGUF OUT_TEXT OUT_JSON
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from q3_eval import Tok

TEXT_SHA256 = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
CONTEXT = 2048
FIRST_CHUNK, LAST_CHUNK = 41, 80  # 1-based, inclusive


def cut(tok: Tok, text: str) -> tuple[bytes, dict]:
    raw = text.encode("utf-8")
    ids = tok.tokenize(text, parse_special=False)
    begin, end = (FIRST_CHUNK - 1) * CONTEXT, LAST_CHUNK * CONTEXT
    if len(ids) < end:
        raise SystemExit(f"text has {len(ids)} tokens, fewer than {end}")
    pieces = tok.pieces(ids)
    if b"".join(pieces) != raw:
        raise SystemExit("token bytes do not reproduce the text; no token-boundary cut is defined")
    start_byte = sum(len(p) for p in pieces[:begin])
    end_byte = start_byte + sum(len(p) for p in pieces[begin:end])
    piece = raw[start_byte:end_byte]
    try:
        cut_text = piece.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"cut is not valid UTF-8: {exc}") from exc
    again = tok.tokenize(cut_text, parse_special=False)
    if again != ids[begin:end]:
        diff = next((i for i, (a, b) in enumerate(zip(again, ids[begin:end])) if a != b), min(len(again), end - begin))
        raise SystemExit(f"re-tokenized cut differs from tokens [{begin}, {end}) (first difference at {diff}, "
                         f"{len(again)} tokens)")
    return piece, {"n_tokens_full_text": len(ids), "token_begin": begin, "token_end": end,
                   "byte_begin": start_byte, "byte_end": end_byte, "n_tokens_cut": len(again)}


def main() -> None:
    text_path, gguf, out_text, out_json = (Path(a) for a in sys.argv[1:5])
    data = text_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TEXT_SHA256:
        raise SystemExit(f"{text_path}: sha256 differs from the E01 text")
    tok = Tok(gguf)
    try:
        piece, rec = cut(tok, data.decode("utf-8"))
    finally:
        tok.close()
    out_text.write_bytes(piece)
    rec = {"source_sha256": TEXT_SHA256, "chunks": [FIRST_CHUNK, LAST_CHUNK], "context": CONTEXT,
           "add_special": False, "parse_special": False, "tokenizer_bos_info": tok.info, **rec,
           "cut_bytes": len(piece), "cut_sha256": hashlib.sha256(piece).hexdigest()}
    out_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
