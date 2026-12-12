"""Estimate H3 transformer payloads from pack metadata without loading weights."""

import argparse
import hashlib
import json
from statistics import median
from pathlib import Path

from onyx.quantize import PackReader


STEPS = 6
BLOCKS = 50
SLOTS = 3  # Previous GPU submission, current block and one prefetched block.
PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
NORMS = ("norm1", "norm2", "attn.q_norm", "attn.k_norm")


def plan(budget, fixed, block):
    """Bound payloads even if all non-projection reads survive until stage exit."""
    for resident in range(BLOCKS, -1, -1):
        streamed = BLOCKS - resident
        # A streamed block may recur at a step boundary. Reserve all three slots.
        slots = SLOTS if streamed else 0
        bound = fixed + (resident + slots) * block
        if bound <= budget:
            return {
                "budget_bytes": budget,
                "resident_blocks": resident,
                "stream_slots": slots,
                "payload_bound_bytes": bound,
                "read_bytes": fixed + (resident + STEPS * streamed) * block,
            }
    return {"budget_bytes": budget, "resident_blocks": None}


def tensor_groups():
    """Mirror the six-step dense text-only access sequence in runtime/native/dit.mm."""
    def weights(prefix, suffixes):
        return {f"{prefix}.{suffix}.weight" for suffix in suffixes}

    projection = set()
    other = {"video_patch_proj.weight", "video_patch_proj.bias", "final_layer.norm.weight"}
    once = {"condition_proj.weight", "condition_proj.bias", "rope.inv_freq", "token_refiner.final_norm.weight"}
    skipped = {"final_layer.video_out.weight", "final_layer.video_out.bias"}
    for i in range(2):
        once.update(weights(f"token_refiner.blocks.{i}", PROJECTIONS + NORMS))
    for i in range(BLOCKS):
        projection.update(weights(f"blocks.{i}", PROJECTIONS))
        other.update(weights(f"blocks.{i}", NORMS))
    for prefix in ["time_embedder.proj_in", "time_embedder.proj_out", "final_layer.adaln_proj.linear",
                   *(f"blocks.{i}.adaln_proj.linear" for i in range(BLOCKS))]:
        skipped.update({prefix + ".weight", prefix + ".bias"})
    return projection, other, once, skipped


def estimate(pack, budgets):
    """Model the current text-only H3 path with a warm modulation cache."""
    header = pack.header
    size = pack.path.stat().st_size
    if (header.get("source_component") != "transformer" or not header.get("complete_component")
            or len(pack.tensors) != len(header["tensors"])):
        raise ValueError("Expected a complete H3 transformer pack with unique tensor names")

    def length(entry, field):
        begin, end = entry[field]
        if not 0 <= begin < end <= size - pack.data_begin:
            raise ValueError(f"Invalid {field} for {entry['name']}")
        return end - begin

    data = {name: length(t, "data_offsets") for name, t in pack.tensors.items()}
    scales = {}
    for name, t in pack.tensors.items():
        if t["dtype"] == "Q4S64" and t.get("scale_dtype") == "F32":
            scales[name] = length(t, "scale_offsets")
            if scales[name] * 8 != data[name]:
                raise ValueError(f"Invalid scale size for {name}")
        elif t["dtype"] not in ("BF16", "F32") or "scale_offsets" in t:
            raise ValueError(f"Unsupported tensor format for {name}")

    projection, other, once, skipped = tensor_groups()
    if set(data) != projection | other | once | skipped or not projection <= scales.keys():
        raise ValueError("Unexpected H3 tensor set or unquantized projection")

    def payload(names):
        return sum(data[n] for n in names)

    # Slots are reused by exact byte length. Equal aggregate sizes alone are insufficient.
    sizes = {}
    for name in PROJECTIONS:
        lengths = {data[f"blocks.{i}.{name}.weight"] for i in range(BLOCKS)}
        if len(lengths) != 1:
            raise ValueError("Expected uniform projection sizes")
        sizes[name] = lengths.pop()
    block = sum(sizes.values())
    ffn = sizes["mlp.fc1"] + sizes["mlp.fc2"]
    active_scales = sum(v for n, v in scales.items() if n not in skipped)
    fixed = payload(once) + STEPS * payload(other) + active_scales
    with pack.path.open("rb") as stream:
        header_hash = hashlib.sha256(stream.read(pack.data_begin)).hexdigest()
    result = {
        "header_sha256": header_hash,
        "pack_bytes": size,
        "skipped_payload_bytes": payload(skipped) + sum(v for n, v in scales.items() if n in skipped),
        "resident_scale_bytes": active_scales,
        "once_data_bytes": payload(once),
        "other_data_bytes_per_step": payload(other),
        "steps": STEPS,
        "blocks": BLOCKS,
    }
    # The W3 estimate assumes dense bit packing, unchanged F32 scales and no padding.
    for recipe, per_block in [("w4", block), ("estimated_w3_ffn", block - ffn // 4)]:
        result[recipe] = {
            "projection_bytes_per_block": per_block,
            "unique_warm_payload_bytes": payload(once | other) + active_scales + BLOCKS * per_block,
            "zero_cache_read_bytes": fixed + STEPS * BLOCKS * per_block,
            "plans": [plan(b, fixed, per_block) for b in budgets],
        }
    return result


def rank_blocks(report, arm=None):
    """Rank whole blocks by median foreground wait, including first use."""
    if report.get("protocol") == "onyx.ab-compare.v1":
        if not arm:
            raise ValueError("Choose one A/B arm with --arm")
        samples = [row for row in report["runs"] if row["arm"] == arm]
    else:
        if arm:
            raise ValueError("--arm requires an onyx.ab-compare.v1 report")
        samples = report["samples"]

    scores = []
    waits = []
    hashes = set()
    for sample in samples:
        stage = sample.get("stages", {}).get("dit", {})
        profile = stage.get("foreground_weight_reads") or sample.get("read_profile")
        if not profile:
            continue
        execution = stage.get("execution") or sample["dit"]
        foreign = sample.get("foreign_native_after", sample.get("overlapping_native_pids"))
        if (execution["modulation_cache_status"] != "hit" or execution["weight_policy"] != "prefetch"
                or execution["weight_cache_budget_bytes"] != 0 or foreign != []
                or sample.get("swap_delta_bytes", 1) > 0):
            raise ValueError("Use uncontended zero-cache prefetch profiles with warm modulation and measured swap")
        hashes.add(sample["png_sha256"])
        steps = profile["step_prefetch_wait_ns"]
        if len(steps) != STEPS or any(ns < 0 for ns in steps):
            raise ValueError("Expected six nonnegative step waits")
        waits.append(steps)
        totals = [0] * BLOCKS
        for key, group in profile["groups"].items():
            if key.startswith("blocks."):
                index = int(key.split(".")[1])
                ns = group["blocked_prefetch_ns"]
                if not 0 <= index < BLOCKS or ns < 0:
                    raise ValueError("Invalid block index or wait duration")
                totals[index] += ns
        scores.append(totals)

    if not scores or len(hashes) != 1:
        raise ValueError("Expected profiled samples for a single reproducible request")
    medians = [median(column) for column in zip(*scores)]
    order = sorted(range(BLOCKS), key=lambda i: (-medians[i], i))
    return {
        "samples": len(scores),
        "png_sha256": hashes.pop(),
        "median_first_step_wait_ns": median(row[0] for row in waits),
        "median_remaining_steps_wait_ns": median(sum(row[1:]) for row in waits),
        "blocks": [{"index": i, "median_blocked_ns": medians[i]} for i in order],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--budget-mib", type=int, nargs="+", default=[4096, 10240])
    parser.add_argument("--read-profile", type=Path, help="DiT read diagnostics or a measured A/B report")
    parser.add_argument("--arm", help="Profiled arm in an A/B report")
    args = parser.parse_args()
    if min(args.budget_mib) <= 0:
        parser.error("Budgets must be positive")
    if args.arm and not args.read_profile:
        parser.error("--arm requires --read-profile")
    result = estimate(PackReader(args.pack), [n << 20 for n in args.budget_mib])
    if args.read_profile:
        try:
            ranking = rank_blocks(json.loads(args.read_profile.read_text()), args.arm)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            parser.error(f"Invalid read profile: {error}")
        result["wait_ranking"] = ranking
        for entry in result["w4"]["plans"]:
            count = entry["resident_blocks"]
            if count is not None:
                entry["candidate_blocks"] = [b["index"] for b in ranking["blocks"][:count]]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
