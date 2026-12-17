#!/usr/bin/env python3
"""An engram manifest for the V4.1 recipe's adapter from a llama.cpp "deepseek41" GGUF directory, either layout of
the GSQ-RCO pack:
- the earlier one (before 2026-10-27): each blk.<L>.engram_embd table ([256, rows] in ggml order) as layer L;
- llama.cpp's (2026-10-27 and later): one per_layer_token_embd table holding the layers' rows one after another, the
  layers and their bucket counts in the first shard's metadata (deepseek41.ple.*).
Accepts any GGML quantization type known to gguf.GGML_QUANT_SIZES whose block size divides 256.
The rows are read in place from the GGUF file. A file seen under two names (the shard-6 link to the
Engram file) counts once.
usage: make-engram-manifest-gguf.py <gguf dir> <out dir>"""
import glob, json, os, re, sys

from gguf import GGML_QUANT_SIZES, GGUFReader


def row_layout(tensor_type, dim=256):
    if tensor_type not in GGML_QUANT_SIZES:
        raise ValueError(f"unsupported GGUF Engram type: {tensor_type}")
    block_size, type_size = GGML_QUANT_SIZES[tensor_type]
    assert dim % block_size == 0, (tensor_type, dim, block_size)
    blocks = dim // block_size
    return blocks * type_size, blocks, block_size


def field(r, key):
    f = r.fields.get(key)
    if f is None:
        return None
    vals = [f.parts[i] for i in f.data]
    out = [v.tolist()[0] if hasattr(v, "tolist") else v for v in vals]
    return out if len(out) != 1 or key.endswith(("layers", "sizes", "offsets", "multipliers")) else out[0]


def entry(path, offset, rows, tensor_type):
    row_bytes, blocks, block_size = row_layout(tensor_type, 256)
    return {
        "file": os.path.basename(path), "rows": rows, "dim": 256, "blocks": blocks, "block_size": block_size,
        "weight_dtype": tensor_type.name, "ggml_type": int(tensor_type),
        "row_bytes": row_bytes, "scale_dtype": None,
        "weight_offset": int(offset), "scale_offset": 0, "weight_bytes": rows * row_bytes, "scale_bytes": 0,
    }


gguf_dir, out_dir = sys.argv[1], sys.argv[2]
seen, readers = set(), []
# real files before links, so a table is named by the file that holds it
paths = sorted(glob.glob(os.path.join(gguf_dir, "*.gguf")), key=lambda p: (os.path.islink(p), p))
for path in paths:
    real = os.path.realpath(path)
    if real not in seen:
        seen.add(real)
        readers.append((path, GGUFReader(path)))

layers, table, ple = {}, None, None
for path, r in readers:
    if field(r, "deepseek41.ple.layers") is not None:
        ple = r
    for t in r.tensors:
        if t.name == "per_layer_token_embd.weight":
            table = (path, t)
        m = re.match(r"blk\.(\d+)\.engram_embd\.weight$", t.name)
        if not m:
            continue
        dim, rows = (int(x) for x in t.shape.tolist())  # ggml order: [256, rows]
        assert dim == 256, (t.name, t.tensor_type.name, dim)
        row_bytes = row_layout(t.tensor_type, dim)[0]
        assert t.n_bytes == rows * row_bytes, (t.name, t.n_bytes, rows, row_bytes)
        layers[m.group(1)] = entry(path, t.data_offset, rows, t.tensor_type)

if not layers and table is not None:
    path, t = table
    assert ple is not None, f"{gguf_dir}: per_layer_token_embd without the first shard's deepseek41.ple metadata"
    dim, total = (int(x) for x in t.shape.tolist())
    assert dim == 256, (t.tensor_type.name, dim)
    row_bytes = row_layout(t.tensor_type, dim)[0]
    assert t.n_bytes == total * row_bytes, (t.tensor_type.name, dim, t.n_bytes, total, row_bytes)
    ids = field(ple, "deepseek41.ple.layers")
    sizes = field(ple, "deepseek41.ple.head_vocab_sizes")
    offsets = field(ple, "deepseek41.ple.head_offsets")
    n_cols = (field(ple, "deepseek41.ple.ngram_size") - 1) * field(ple, "deepseek41.ple.heads_per_ngram")
    assert len(sizes) == len(ids) * n_cols and len(offsets) == len(sizes), (len(ids), n_cols, len(sizes))
    start = 0
    for e, layer in enumerate(ids):
        rows = sum(sizes[e * n_cols:(e + 1) * n_cols])
        assert offsets[e * n_cols] == start, (layer, offsets[e * n_cols], start)  # the layer's first row
        layers[str(layer)] = entry(path, t.data_offset + start * row_bytes, rows, t.tensor_type)
        start += rows
    assert start == total, (start, total)

assert layers, f"no Engram tables (blk.N.engram_embd or per_layer_token_embd) in {gguf_dir}"
os.makedirs(out_dir, exist_ok=True)
manifest = {"source": os.path.abspath(gguf_dir), "base_dir": os.path.abspath(gguf_dir), "layers": layers}
with open(os.path.join(out_dir, "engram-manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
print(f"{out_dir}/engram-manifest.json: layers {sorted(layers, key=int)} from {gguf_dir}")
