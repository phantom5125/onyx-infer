import json
import struct
from pathlib import Path

import pytest

from benchmarks import dit_weight_budget as budget
from onyx.quantize import MAGIC, PackReader


def test_slot_reservations_and_full_residency():
    # 10 bytes of fixed payload, 100 bytes per block.
    assert budget.plan(309, 10, 100)["resident_blocks"] is None
    assert budget.plan(310, 10, 100)["resident_blocks"] == 0
    assert budget.plan(410, 10, 100)["read_bytes"] == 10 + 100 * (1 + 49 * 6)
    assert budget.plan(5009, 10, 100)["resident_blocks"] == 46
    full = budget.plan(5010, 10, 100)
    assert (full["resident_blocks"], full["stream_slots"], full["read_bytes"]) == (50, 0, 5010)


@pytest.fixture
def pack(tmp_path):
    projections, other, once, skipped = budget.tensor_groups()
    tensors = []
    offset = 0
    for name in sorted(projections | other | once | skipped):
        size = 32 if name in projections else 2
        entry = dict(name=name, dtype="BF16", data_offsets=[offset, offset + size])
        offset += size
        if name in projections:
            entry.update(dtype="Q4S64", scale_dtype="F32", scale_offsets=[offset, offset + 4])
            offset += 4
        tensors.append(entry)
    header = json.dumps(dict(format="onyx.pack.v1", source_component="transformer",
                             complete_component=True, tensors=tensors)).encode()
    path = tmp_path / "test.onxpack"
    path.write_bytes(MAGIC + struct.pack("<Q", len(header)) + header + bytes(offset))
    return PackReader(path)


def test_scales_only_read_once_and_only_block_ffns_shrink(pack):
    result = budget.estimate(pack, [1 << 20])
    assert result["resident_scale_bytes"] == 200 * 4
    assert result["once_data_bytes"] == 20 * 2
    assert result["other_data_bytes_per_step"] == 203 * 2
    assert result["skipped_payload_bytes"] == 108 * 2
    assert result["w4"]["zero_cache_read_bytes"] == 40 + 800 + 6 * (406 + 200 * 32)
    assert result["estimated_w3_ffn"]["unique_warm_payload_bytes"] == 40 + 800 + 406 + 100 * (32 + 24)


def test_refuse_unexpected_layout(pack):
    pack.tensors["blocks.0.mlp.fc1.weight"]["scale_offsets"] = [0, 3]
    with pytest.raises(ValueError, match="scale size"):
        budget.estimate(pack, [])
    pack.tensors.pop("blocks.0.mlp.fc1.weight")
    with pytest.raises(ValueError, match="complete"):
        budget.estimate(pack, [])


def test_w4_report_matches_native_read_counters():
    results = Path(__file__).resolve().parents[1] / "benchmarks/results"
    report = json.loads((results / "h3-dit-weight-budget-v1.json").read_text())
    measured = json.loads((results / "m5-max-36gb-dit-weight-residency-v1.json").read_text())
    for run in measured["direct_dit_stage"]["runs"]:
        metric = {0: "zero_cache_read_bytes", 10: "unique_warm_payload_bytes"}[run["budget_gib"]]
        assert report["w4"][metric] == run["weight_cache"]["read_bytes"]
    for recipe in ("w4", "estimated_w3_ffn"):
        row = report[recipe]
        fixed = report["once_data_bytes"] + report["resident_scale_bytes"] + 6 * report["other_data_bytes_per_step"]
        assert row["plans"] == [budget.plan(p["budget_bytes"], fixed, row["projection_bytes_per_block"])
                                for p in row["plans"]]


def test_rank_archived_block_waits():
    results = Path(__file__).resolve().parents[1] / "benchmarks/results"
    trace = json.loads((results / "m5-max-36gb-dit-read-diagnostics-v1.json").read_text())
    ranking = budget.rank_blocks(trace)
    assert ranking["samples"] == 3
    assert ranking["median_first_step_wait_ns"] == 1454814382
    assert ranking["median_remaining_steps_wait_ns"] == 50236890
    assert [b["index"] for b in ranking["blocks"][:10]] == [1, 42, 14, 37, 20, 41, 49, 33, 26, 44]


def test_rank_one_measured_arm():
    stage = {
        "execution": {"modulation_cache_status": "hit", "weight_policy": "prefetch",
                      "weight_cache_budget_bytes": 0},
        "foreground_weight_reads": {
            "step_prefetch_wait_ns": [20, 1, 1, 1, 1, 1],
            "groups": {"blocks.2.x": {"blocked_prefetch_ns": 4}, "blocks.2.y": {"blocked_prefetch_ns": 3},
                       "blocks.1.x": {"blocked_prefetch_ns": 7}, "other": {"blocked_prefetch_ns": 20}},
        },
    }
    sample = dict(arm="control", stages={"dit": stage}, foreign_native_after=[], swap_delta_bytes=0, png_sha256="a")
    report = {"protocol": "onyx.ab-compare.v1", "runs": [{"arm": "other"}, sample]}
    ranking = budget.rank_blocks(report, "control")
    assert ranking["blocks"][:3] == [{"index": 1, "median_blocked_ns": 7}, {"index": 2, "median_blocked_ns": 7},
                                    {"index": 0, "median_blocked_ns": 0}]
    with pytest.raises(ValueError, match="Choose one"):
        budget.rank_blocks(report)
    for change in (dict(foreign_native_after=[12]), dict(swap_delta_bytes=1), dict(png_sha256="b")):
        report["runs"] = [sample, {**sample, **change}]
        with pytest.raises(ValueError):
            budget.rank_blocks(report, "control")
