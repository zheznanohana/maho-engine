import json, re, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = next((ROOT / "engine/basalt").glob("*/bin/basalt.exe")).parent.parent
sys.path.insert(0, str(BASE / "tools"))
from model_file import ModelFile

PACK = ROOT / "models/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
DEFAULT_TXT = BASE / "data/draft-vocab/qwen4-mtp.txt"
OUT_DIR = ROOT / "profiles"
OUT_DIR.mkdir(exist_ok=True)


def is_cjk_str(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef" for ch in s)


def decode_gpt2_bytes():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    m = ModelFile(str(PACK))
    vocab_raw = json.loads(m.read("tokenizer/vocab.json"))
    b2u = decode_gpt2_bytes()
    id_to_text = {}
    for tok, tid in vocab_raw.items():
        try:
            raw = bytes(b2u[c] for c in tok)
            id_to_text[tid] = raw.decode("utf-8", errors="ignore")
        except KeyError:
            id_to_text[tid] = tok

    n_vocab = max(id_to_text) + 1
    default_ids = [
        int(x)
        for line in DEFAULT_TXT.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
        for x in line.split()
    ]
    default_set = set(default_ids)

    # In BPE vocabularies, lower token IDs correspond directly to higher merge frequency in pretraining corpus!
    cjk_ids = sorted(tid for tid, txt in id_to_text.items() if txt and is_cjk_str(txt))
    cjk_in_default = sum(1 for tid in default_ids if tid in set(cjk_ids))
    print(f"Vocab size: {n_vocab} | Default draft vocab: {len(default_ids)} (CJK tokens in default: {cjk_in_default}) | Total CJK in vocab: {len(cjk_ids)}")

    # 1) Bilingual ZH+EN+Code 24K base (keep top EN/code/control + top 10K CJK tokens)
    # Control / ASCII / high-freq tokens
    control_ids = [tid for tid in default_ids if tid < 512 or tid >= 248000]
    en_default = [tid for tid in default_ids if 512 <= tid < 248000 and tid not in set(cjk_ids)]
    # Top 12,000 most frequent CJK tokens (lowest BPE IDs)
    top_cjk_12k = cjk_ids[:12000]
    top_cjk_8k = cjk_ids[:8000]
    top_cjk_16k = cjk_ids[:16000]

    # Variant A: Balanced 24K bilingual (base only, strictly ascending)
    v_24k = sorted(set(control_ids) | set(en_default[:14000]) | set(top_cjk_12k))
    # Variant B: Compact 16K ultra-fast bilingual (smaller head GEMV!)
    v_16k = sorted(set(control_ids) | set(en_default[:8500]) | set(top_cjk_8k))
    # Variant C: Two-tier! Base 14K (fast default: control + top 7K EN/code + top 7K CJK) + Added 14K (next EN + next CJK)
    base_14k = sorted(set(control_ids) | set(en_default[:7000]) | set(cjk_ids[:7000]))
    base_set = set(base_14k)
    added_14k = sorted((set(en_default[7000:14000]) | set(top_cjk_16k[7000:16000])) - base_set)
    v_tiered = base_14k + added_14k

    # Variant D: Full 36K (default 24K + top 14K CJK not in default)
    v_36k = sorted(default_set | set(cjk_ids[:14000]))

    outputs = {
        "draft_vocab_zh_en_16k.bin": v_16k,
        "draft_vocab_zh_en_24k.bin": v_24k,
        "draft_vocab_zh_tiered_14k_14k.bin": v_tiered,
        "draft_vocab_zh_en_36k.bin": v_36k,
    }
    for fname, ids in outputs.items():
        p = OUT_DIR / fname
        p.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
        cjk_n = sum(1 for x in ids if x in set(cjk_ids))
        print(f"Wrote {p.name}: {len(ids)} ids ({cjk_n} CJK, {p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
