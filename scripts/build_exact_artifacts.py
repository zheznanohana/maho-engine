"""Build local exact-slot hybrid .prof files, scaled D+C LoRA variants, and blended routers."""
import json, math, struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SHIPPED_PROF = ROOT / "engine/basalt/basalt-v0.11.0-ampere.4-windows-x64/data/profiles/qwen4exp-40x256.prof"
REMOE_PROF = ROOT / "profiles/remoe/remoe_dyn_1450.prof"
OUT_DIR = ROOT / "profiles/remoe"

# Exact measured RTX 3060 6GB per-layer CPU-late wait times (us)
T_LAYER_US = [
    991.5, 849.0, 832.6, 583.0, 747.8, 723.2, 691.9, 607.5, 826.6, 696.6,
    689.0, 746.7, 717.9, 929.8, 1073.8, 481.6, 581.1, 520.4, 838.7, 379.6,
    372.0, 560.0, 713.7, 604.8, 320.5, 588.0, 676.0, 472.4, 408.3, 467.7,
    464.8, 493.1, 440.3, 434.0, 435.9, 367.5, 495.3, 327.4, 403.7, 415.5,
]

def read_prof(path: Path) -> list[tuple[int, int]]:
    b = path.read_bytes()
    hdr = struct.unpack_from("<5I", b, 0)
    assert hdr == (1, 40, 256, 10240, 10240), f"Unexpected header {hdr} in {path}"
    return [struct.unpack_from("<HH", b, 20 + 4 * i) for i in range(10240)]

def write_prof(path: Path, ranked_pairs: list[tuple[int, int]]):
    assert len(ranked_pairs) == 10240 and len(set(ranked_pairs)) == 10240
    buf = bytearray()
    buf += struct.pack("<5I", 1, 40, 256, 10240, 10240)
    for l, e in ranked_pairs:
        buf += struct.pack("<HH", l, e)
    for l, e in ranked_pairs:
        buf += struct.pack("<HH", l, e)
    path.write_bytes(bytes(buf))

def build_hybrid_profs():
    shipped = read_prof(SHIPPED_PROF)
    remoe = read_prof(REMOE_PROF)

    # Per-layer rank within each profile (0 = hottest, 255 = coldest)
    ship_rank = {l: {} for l in range(40)}
    rem_rank = {l: {} for l in range(40)}
    for p_list, target in [(shipped, ship_rank), (remoe, rem_rank)]:
        ctr = [0] * 40
        for l, e in p_list:
            target[l][e] = ctr[l]
            ctr[l] += 1

    # Global rank in shipped (captures natural cross-layer importance on huge multi-domain corpus!)
    ship_global = {pair: idx for idx, pair in enumerate(shipped)}
    rem_global = {pair: idx for idx, pair in enumerate(remoe)}

    # Compute per-layer slot counts proportional to T_LAYER_US^0.35 (gentle latency tilt, zero starvation!)
    t_arr = np.array(T_LAYER_US, dtype=np.float64)
    weights = (t_arr / t_arr.mean()) ** 0.35

    for total_slots, name, w_ship in [
        (1340, "remoe_hybrid_1340.prof", 0.65),
        (1240, "remoe_hybrid_1240.prof", 0.65),
        (1340, "shipped_lat_1340.prof", 0.90),
    ]:
        raw = weights / weights.sum() * total_slots
        slots = np.floor(raw).astype(int)
        # Ensure min >= 24 per layer
        slots = np.clip(slots, 24, 52)
        diff = total_slots - int(slots.sum())
        order = np.argsort(-(raw - slots) if diff > 0 else (raw - slots))
        for i in range(abs(diff)):
            slots[order[i % 40]] += 1 if diff > 0 else -1
        assert int(slots.sum()) == total_slots

        # For each layer, score each of 256 experts by blended reciprocal rank (high = hotter)
        per_layer_order = []
        for l in range(40):
            scored = []
            for e in range(256):
                rs = ship_rank[l][e]
                rr = rem_rank[l][e]
                # Blend shipped (multi-domain: code+json+en+zh) + remoe (our bilingual)
                score = w_ship / (rs + 12.0) + (1.0 - w_ship) / (rr + 12.0)
                scored.append((score, e))
            scored.sort(reverse=True)
            per_layer_order.append([e for _, e in scored])

        # First `total_slots` entries: EXACTLY `slots[l]` hottest experts per layer,
        # interleaved by normalized intra-layer rank so even a small truncation stays balanced!
        hot = []
        cold = []
        for l in range(40):
            k = int(slots[l])
            for r, e in enumerate(per_layer_order[l]):
                if r < k:
                    # priority within hot set: normalized rank r/k (tiebreak by T_LAYER_US)
                    hot.append((r / max(k, 1), -T_LAYER_US[l], l, e))
                else:
                    # cold set ordered by shipped+remoe global score for RAM complement!
                    gscore = w_ship * ship_global[(l, e)] + (1.0 - w_ship) * rem_global[(l, e)]
                    cold.append((gscore, l, e))
        hot.sort()
        cold.sort()
        ranked = [(l, e) for _, _, l, e in hot] + [(l, e) for _, l, e in cold]
        out_path = OUT_DIR / name
        write_prof(out_path, ranked)
        # Verify top total_slots distribution
        from collections import Counter
        c = Counter(l for l, _ in ranked[:total_slots])
        c1200 = Counter(l for l, _ in ranked[:1200])
        print(f"Wrote {out_path.name}: top{total_slots} min={min(c.values())} max={max(c.values())} | top1200 min={min(c1200.values())} max={max(c1200.values())}")

def build_scaled_loras():
    src = OUT_DIR / "remoe_dc_sweet_lora.safetensors"
    raw = src.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hlen].decode("utf-8"))
    body = raw[8 + hlen:]
    for alpha, tag in [(8, "s025"), (12, "s037"), (16, "s050"), (22, "s069")]:
        nh = json.loads(json.dumps(hdr))
        nh["__metadata__"] = {"r": "32", "lora_alpha": str(alpha)}
        hb = json.dumps(nh, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((-len(hb)) % 8)
        out = OUT_DIR / f"remoe_dc_sweet_{tag}.safetensors"
        out.write_bytes(struct.pack("<Q", len(hb)) + hb + body)
        print(f"Wrote {out.name} (r=32, alpha={alpha}, scale={alpha/32:.3f})")

def bf16_bytes_to_f32(b: bytes) -> np.ndarray:
    u16 = np.frombuffer(b, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    u16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return u16.tobytes()

def build_blended_routers():
    orig_raw = (ROOT / "profiles/orig_stq_routers_40x256x2048_bf16.bin").read_bytes()
    sweet_raw = (OUT_DIR / "remoe_d_sweet.safetensors").read_bytes()
    hlen = struct.unpack("<Q", sweet_raw[:8])[0]
    hdr = json.loads(sweet_raw[8:8 + hlen].decode("utf-8"))
    body_off = 8 + hlen

    sweet_layers = {}
    for k, m in hdr.items():
        if k == "__metadata__": continue
        nums = [int(p) for p in k.replace(".", " ").split() if p.isdigit()]
        lo, hi = m["data_offsets"]
        sweet_layers[nums[0]] = sweet_raw[body_off + lo:body_off + hi]

    for alpha in [0.25, 0.40]:
        new_hdr = {"__metadata__": {"blend_alpha": str(alpha)}}
        blobs = []
        off = 0
        for l in range(40):
            w0 = bf16_bytes_to_f32(orig_raw[l * 1048576:(l + 1) * 1048576])
            w1 = bf16_bytes_to_f32(sweet_layers[l])
            wb = f32_to_bf16_bytes((1.0 - alpha) * w0 + alpha * w1)
            new_hdr[f"blk.{l}.ffn_gate_inp.weight"] = {"dtype": "BF16", "shape": [256, 2048], "data_offsets": [off, off + len(wb)]}
            blobs.append(wb)
            off += len(wb)
        hb = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((-len(hb)) % 8)
        out = OUT_DIR / f"remoe_blend_a{int(alpha*100):02d}.safetensors"
        out.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
        print(f"Wrote {out.name} ({out.stat().st_size} bytes)")

if __name__ == "__main__":
    build_hybrid_profs()
    build_scaled_loras()
    build_blended_routers()
