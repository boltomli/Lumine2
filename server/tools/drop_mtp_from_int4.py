"""Build a --drop-mtp copy of an existing int4 artifact.

The int4 artifact stores every tensor in safetensors shards and keeps the
draft head in its own shard, so the draft head can be dropped without
re-quantizing: rewrite the shard that holds the "mtp." tensors, copy the
others verbatim, and update the index and the metadata.

    python server/tools/drop_mtp_from_int4.py SRC DST
"""
from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SKIP = {"config.json", "model.safetensors.index.json"}


def shard_tensor_bytes(path: Path) -> int:
    """Sum of the tensor byte sizes in a safetensors file, read from its header."""
    with path.open("rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
    return sum(meta["data_offsets"][1] - meta["data_offsets"][0]
               for key, meta in header.items() if key != "__metadata__")


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(argv[1]), Path(argv[2])
    dst.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    dropped = [k for k in weight_map if k.startswith("mtp.")]
    shards = sorted(set(weight_map.values()))
    print(f"dropping {len(dropped)} draft-head tensors from {len(shards)} shards")

    for name in shards:
        target = dst / name
        if not any(k.startswith("mtp.") for k, v in weight_map.items() if v == name):
            shutil.copy2(src / name, target)
            continue
        tensors = {}
        with safe_open(src / name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("mtp."):
                    continue
                tensors[key] = handle.get_tensor(key)
        save_file(tensors, str(target), metadata={"format": "pt"})
        print(f"rewrote {name}: {len(tensors)} tensors")

    for key in dropped:
        weight_map.pop(key, None)
    index["weight_map"] = weight_map
    # The draft head is gone, so the index must not claim its bytes.
    index["metadata"] = {"total_size": sum(shard_tensor_bytes(dst / name)
                                             for name in sorted(set(weight_map.values())))}
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8")

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg.setdefault("sash_quantization", {})["dropped_mtp"] = True
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Everything that is not a shard or the index is metadata (tokenizer, chat
    # template, generation config) and is copied verbatim.
    for extra in src.iterdir():
        if extra.is_file() and extra.suffix != ".safetensors" and extra.name not in SKIP:
            shutil.copy2(extra, dst / extra.name)
    print(f"wrote {dst} ({index['metadata']['total_size'] / 2**20:.0f} MiB of tensors, "
          f"{len(weight_map)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
