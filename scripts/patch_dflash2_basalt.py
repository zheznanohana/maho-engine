"""Surgically hot-patch the `dflash2` section + trailing `meta` section inside a .basalt pack.
Uses Basalt's own dflash2_attach.dflash2_record & write_section so NVFP4_PLANES / Q8_0 / BF16 rounding
and per-tensor FP32 scales match the engine 100%.
Backs up original `dflash2` + `meta` before first patch so `--restore` restores bit-for-bit in ~2s.
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = next((ROOT / "engine/basalt").glob("*/bin/basalt.exe")).parent.parent
sys.path.insert(0, str(BASE / "tools"))
sys.path.insert(0, str(BASE / "tools/convert"))
sys.path.insert(0, str(ROOT / "engine/basalt-src/tools/convert"))
from model_file import ModelFile, build_header, pack_id_of, HEADER_BYTES

DEFAULT_PACK = ROOT / "models/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
BAK_DF2 = ROOT / "profiles/orig_stq_dflash2.bin"
BAK_META = ROOT / "profiles/orig_stq_meta.json"


def sha256_slice(f, off: int, size: int) -> bytes:
    h = hashlib.sha256()
    f.seek(off)
    rem = size
    while rem > 0:
        chunk = f.read(min(8 * 1024 * 1024, rem))
        if not chunk:
            raise EOFError("Unexpected EOF hashing section")
        h.update(chunk)
        rem -= len(chunk)
    return h.digest()


def backup_original(pack: Path):
    m = ModelFile(str(pack))
    df_off, df_size, _ = m.sections["dflash2"]
    mt_off, mt_size, _ = m.sections["meta"]
    assert mt_off + mt_size == pack.stat().st_size, "Expected meta to be the last section"
    BAK_DF2.parent.mkdir(parents=True, exist_ok=True)
    if not (BAK_DF2.exists() and BAK_DF2.stat().st_size == df_size):
        with pack.open("rb") as f, BAK_DF2.open("wb") as out:
            f.seek(df_off)
            rem = df_size
            while rem > 0:
                chunk = f.read(min(8 * 1024 * 1024, rem))
                out.write(chunk)
                rem -= len(chunk)
        print(f"Backed up original dflash2 ({df_size} bytes) -> {BAK_DF2}")
    else:
        print(f"Original dflash2 backup already exists: {BAK_DF2}")
    if not (BAK_META.exists() and BAK_META.stat().st_size == mt_size):
        BAK_META.write_bytes(m.read("meta"))
        print(f"Backed up original meta ({mt_size} bytes) -> {BAK_META}")
    else:
        print(f"Original meta backup already exists: {BAK_META}")


def write_df2_and_meta(pack: Path, df2_bytes_path: Path, meta_bytes: bytes):
    m = ModelFile(str(pack))
    df_off, df_size, _ = m.sections["dflash2"]
    mt_off, mt_size, _ = m.sections["meta"]
    assert mt_off + mt_size == pack.stat().st_size, "meta must be the trailing section"
    new_df_size = df2_bytes_path.stat().st_size
    assert new_df_size <= df_size, f"dflash2 too large: new={new_df_size} > existing={df_size}"

    table = [(n, m.part_of[n], *m.sections[n]) for n in m.names()]
    with pack.open("r+b") as f:
        # 1. Overwrite dflash2 in-place
        f.seek(df_off)
        with df2_bytes_path.open("rb") as src:
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        # 2. Rewrite trailing meta and truncate cleanly
        f.seek(mt_off)
        f.write(meta_bytes)
        new_file_size = mt_off + len(meta_bytes)
        f.truncate(new_file_size)
        f.flush()

        new_df_sha = sha256_slice(f, df_off, new_df_size)
        new_mt_sha = hashlib.sha256(meta_bytes).digest()

        new_table = []
        for name, part, off, size, digest in table:
            if name == "dflash2":
                new_table.append((name, part, off, new_df_size, new_df_sha))
            elif name == "meta":
                new_table.append((name, part, mt_off, len(meta_bytes), new_mt_sha))
            else:
                new_table.append((name, part, off, size, digest))

        new_pack_id = pack_id_of(new_table)
        new_hdr = build_header(0, 0, new_pack_id, new_file_size, new_table)
        assert len(new_hdr) == HEADER_BYTES
        f.seek(0)
        f.write(new_hdr)
        f.flush()

    m2 = ModelFile(str(pack))
    assert m2.verify("dflash2"), "dflash2 verification FAILED!"
    assert m2.verify("meta"), "meta verification FAILED!"
    print(f"SUCCESS! Patched dflash2 (sha={new_df_sha.hex()[:12]}) & meta (sha={new_mt_sha.hex()[:12]}), file_size={new_file_size}")


def patch_from_dir(drafter_dir: Path, pack: Path):
    import dflash2_attach as DF
    src, cfg_path = drafter_dir / "model.safetensors", drafter_dir / "config.json"
    assert src.is_file() and cfg_path.is_file(), f"Missing model.safetensors or config.json in {drafter_dir}"
    backup_original(pack)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else int(kv.get("qwen4exp.vocab_size", 0))
    rec = DF.dflash2_record(src, json.loads(cfg_path.read_text()), int(kv["qwen4exp.embedding_length"]), vocab, int(kv["qwen4exp.block_count"]))
    tmp_bin = drafter_dir / "_dflash2_section.tmp.bin"
    try:
        with tmp_bin.open("wb") as out:
            DF.write_section(src, rec["tensors"], out)
            rec["bytes"] = out.tell()
        meta["dflash2"] = rec
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        write_df2_and_meta(pack, tmp_bin, meta_bytes)
    finally:
        tmp_bin.unlink(missing_ok=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python patch_dflash2_basalt.py <drafter_dir | --restore | --dry-run> [pack.basalt]")
        return
    cmd = sys.argv[1]
    pack = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_PACK
    if cmd == "--dry-run":
        m = ModelFile(str(pack))
        df_off, df_size, _ = m.sections["dflash2"]
        mt_off, mt_size, _ = m.sections["meta"]
        print(f"DRY-RUN OK: dflash2=({df_off}, {df_size}) meta=({mt_off}, {mt_size}) eof={pack.stat().st_size} match={mt_off+mt_size==pack.stat().st_size}")
        return
    if cmd == "--restore":
        assert BAK_DF2.is_file() and BAK_META.is_file(), "Missing backup files!"
        write_df2_and_meta(pack, BAK_DF2, BAK_META.read_bytes())
        print("Restored original dflash2 & meta bit-for-bit.")
        return
    patch_from_dir(Path(cmd), pack)


if __name__ == "__main__":
    main()
