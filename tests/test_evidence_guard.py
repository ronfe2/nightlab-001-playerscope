"""Regression for the EvidenceGuard defect found in the C / point=(765,262) run."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import pipeline as pl  # noqa: E402

RUN = json.loads((ROOT / "tests" / "fixtures" / "run_C_point765_262.json").read_text())
TRACK = json.loads((ROOT / "outputs" / "p2.2" / "track_C_122frames.json").read_text())
SAMPLE_IDX = RUN["meta"]["vlm"]["sample_frames"]
METAS = [TRACK["tracking"][i] for i in range(len(TRACK["tracking"])) if TRACK["tracking"][i]["src_frame"] in SAMPLE_IDX]
TIMES = [m["t"] for m in METAS]


def test_event2_with_out_of_interval_evidence_is_not_ok():
    """3.5-6.9s 的事件引用了区间外的 8.6/10.4s：可以有直接证据，但绝不判 ok。"""
    ev = [e for e in RUN["events"] if e["start_s"] == 3.5][0]
    out = pl.evidence_guard([ev], METAS, TIMES)["events"][0]
    assert out["guard_verdict"] == "uncertain", out
    assert "evidence_outside_interval" in out["guard_flags"]
    assert out["direct_evidence_times"] == [5.2, 6.9]
    assert out["context_evidence_times"] == [8.6, 10.4]


def test_event_without_direct_evidence_is_rejected():
    ev = {"start_s": 3.5, "end_s": 5.0, "observed_action": "向右侧跑动",
          "evidence_frames": [6, 7], "target_visibility": "clear",
          "ball_state": "no_ball_visible", "uncertainty": ""}
    out = pl.evidence_guard([ev], METAS, TIMES)["events"][0]
    assert out["guard_verdict"] == "reject", out
    assert "no_direct_evidence_in_interval" in out["guard_flags"]


def test_tolerance_never_bridges_seconds():
    ev = [e for e in RUN["events"] if e["start_s"] == 6.9][0]
    out = pl.evidence_guard([ev], METAS, TIMES)["events"][0]
    assert out["direct_evidence_times"] == [10.4, 12.1]
    assert all(abs(t - 12.1) < 0.5 or 6.9 <= t <= 12.1 for t in out["direct_evidence_times"])


def test_times_used_as_frame_indices_are_mapped():
    ev = {"start_s": 8.6, "end_s": 12.1, "observed_action": "球在脚边",
          "evidence_frames": [8.6, 9.4, 10.6, 12.1], "target_visibility": "clear",
          "ball_state": "at_feet", "uncertainty": ""}
    out = pl.evidence_guard([ev], METAS, TIMES)["events"][0]
    assert out["guard_verdict"] == "ok", out
    assert out["direct_evidence_times"] == [8.6, 10.4, 12.1]   # 9.4/10.6 落到最近采样点后去重


if __name__ == "__main__":
    test_event2_with_out_of_interval_evidence_is_not_ok()
    test_event_without_direct_evidence_is_rejected()
    test_tolerance_never_bridges_seconds()
    test_times_used_as_frame_indices_are_mapped()
    print("all evidence-guard tests passed")
