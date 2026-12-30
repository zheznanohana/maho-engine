"""Surgically patch the 40 BF16 router weights (blk.0..39.ffn_gate_inp.weight) inside a .basalt pack's `dense` section.
Updates ONLY those 40 contiguous 1 MiB slices + the 64 KiB header's `dense` SHA-256 and pack_id.
Automatically backs up the original 40 MiB routers before first patch so --restore restores bit-for-bit.
"""
import hashlib, json, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = next((ROOT / "engine/basalt").glob("*/bin/basalt.exe")).parent.parent
sys.path.insert(0, str(BASE / "tools"))
from model_file import ModelFile, build_header, pack_id_of, HEADER_BYTES

DEFAULT_PACK = ROOT / "models/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
BACKUP_PATH = ROOT / "profiles/orig_stq_routers_40x256x2048_bf16.bin"


def parse_router_offsets(pack_path: Path) -> tuple[int, int, dict[int, tuple[int, int]]]:
    m = ModelFile(str(pack_path))
    dense_off, dense_size, _ = m.sections["dense"]
    idx_lines = m.read("dense.index").decode("utf-8").splitlines()
    routers = {}
    for line in idx_lines:
        parts = line.split()
        if len(parts) >= 9 and parts[0].endswith(".ffn_gate_inp.weight") and parts[0].startswith("blk."):
            layer = int(parts[0].split(".")[1])
            rel_off = int(parts[3])
            nbytes = int(parts[4])
            dim0, dim1 = int(parts[7]), int(parts[8])
            assert dim0 == 2048 and dim1 == 256 and nbytes == 256 * 2048 * 2, f"Unexpected router spec: {line}"
            routers[layer] = (rel_off, nbytes)
    assert len(routers) == 40, f"Expected 40 routers, found {len(routers)}"
    return dense_off, dense_size, routers


def load_safetensors_bf16(path: Path) -> dict[int, bytes]:
    raw = path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    body_off = 8 + hlen
    out = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        assert meta["dtype"] == "BF16", f"{k} dtype is {meta['dtype']}, expected BF16"
        assert meta["shape"] == [256, 2048], f"{k} shape is {meta['shape']}, expected [256, 2048]"
        lo, hi = meta["data_offsets"]
        # Accept keys like "layers.0.mlp.gate.weight", "blk.0.ffn_gate_inp.weight", or "router.0"
        nums = [int(p) for p in k.replace(".", " ").split() if p.isdigit()]
        assert nums, f"Cannot parse layer index from key: {k}"
        layer = nums[0]
        blob = raw[body_off + lo:body_off + hi]
        assert len(blob) == 1048576
        out[layer] = blob
    assert len(out) == 40, f"Expected 40 routers in {path}, got {len(out)}"
    return out


def backup_original(pack_path: Path, dense_off: int, routers: dict[int, tuple[int, int]]):
    if BACKUP_PATH.exists() and BACKUP_PATH.stat().st_size == 40 * 1048576:
        print(f"Backup already exists: {BACKUP_PATH}")
        return
    BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with pack_path.open("rb") as f, BACKUP_PATH.open("wb") as out:
        for l in range(40):
            rel_off, nbytes = routers[l]
            f.seek(dense_off + rel_off)
            out.write(f.read(nbytes))
    print(f"Saved 40 MiB original router backup -> {BACKUP_PATH}")


def apply_routers(pack_path: Path, new_routers: dict[int, bytes]):
    dense_off, dense_size, routers = parse_router_offsets(pack_path)
    backup_original(pack_path, dense_off, routers)

    # Read existing table from ModelFile
    m = ModelFile(str(pack_path))
    table = []
    for name in m.names():
        off, size, digest = m.sections[name]
        part = m.part_of[name]
        table.append([name, part, off, size, digest])
    file_size = pack_path.stat().st_size

    # Write 40 router slices in-place and recompute dense SHA-256
    with pack_path.open("r+b") as f:
        for l in range(40):
            rel_off, nbytes = routers[l]
            blob = new_routers[l]
            assert len(blob) == nbytes
            f.seek(dense_off + rel_off)
            f.write(blob)
        f.flush()

        h = hashlib.sha256()
        f.seek(dense_off)
        rem = dense_size
        while rem > 0:
            chunk = f.read(min(8 * 1024 * 1024, rem))
            h.update(chunk)
            rem -= len(chunk)
        new_dense_sha = h.digest()

        new_table = []
        for row in table:
            if row[0] == "dense":
                new_table.append((row[0], row[1], row[2], row[3], new_dense_sha))
            else:
                new_table.append(tuple(row))

        new_pack_id = pack_id_of(new_table)
        new_hdr = build_header(0, 0, new_pack_id, file_size, new_table)
        assert len(new_hdr) == HEADER_BYTES
        f.seek(0)
        f.write(new_hdr)
        f.flush()

    m2 = ModelFile(str(pack_path))
    assert m2.verify("dense"), "dense section verification FAILED!"
    print(f"SUCCESS! Patched 40 routers & verified dense SHA-256={new_dense_sha.hex()[:16]}...")


def main():
    if len(sys.argv) < 2:
        print("Usage: python patch_remoe_basalt.py <remoe.safetensors | --restore | --dry-run> [pack.basalt]")
        return
    cmd = sys.argv[1]
    pack = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_PACK
    if cmd == "--dry-run":
        dense_off, dense_size, routers = parse_router_offsets(pack)
        print(f"DRY-RUN OK: {pack.name} | dense_off={dense_off} dense_size={dense_size} | 40 routers verified")
        backup_original(pack, dense_off, routers)
        return
    if cmd == "--restore":
        raw = BACKUP_PATH.read_bytes()
        assert len(raw) == 40 * 1048576
        routers = {l: raw[l * 1048576:(l + 1) * 1048576] for l in range(40)}
        apply_routers(pack, routers)
        print("Restored original routers bit-for-bit.")
        return
    new_routers = load_safetensors_bf16(Path(cmd))
    apply_routers(pack, new_routers)


if __name__ == "__main__":
    main()
