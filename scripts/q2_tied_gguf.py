"""Q2 arm T, build step: copy a GGUF without ``output.weight`` (registered in docs/experiment-log.md, Q2).

Step 0 must have shown ``token_embd.weight`` and ``output.weight`` byte-identical in the source. Every
metadata field and every other tensor is copied unchanged (gguf-py's ``gguf_new_metadata`` copy loop,
with no metadata change). llama.cpp's Qwen3 loader then uses ``token_embd`` as the output matrix.

Usage: ``python scripts/q2_tied_gguf.py SRC.gguf DST.gguf`` (gguf-py from ``.cache/llama.cpp/gguf-py``).
"""

from __future__ import annotations

import sys

import gguf

DROP = "output.weight"


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    reader = gguf.GGUFReader(src)
    names = {t.name for t in reader.tensors}
    if DROP not in names or "token_embd.weight" not in names:
        raise SystemExit(f"{src}: expected both token_embd.weight and {DROP}")
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
    kept = [t for t in reader.tensors if t.name != DROP]
    for t in kept:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in kept:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    writer.close()
    print(f"wrote {dst}: {len(kept)} tensors (dropped {DROP})")


if __name__ == "__main__":
    main()
