"""Fixed regression: the truncated VLM output that used to lose all 7 events.

Run: .venv/bin/python -m pytest tests/ -q      (or executar direto: python tests/test_parse_recovery.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import pipeline as pl  # noqa: E402

RAW = (ROOT / "tests" / "fixtures" / "truncated_vlm_output.txt").read_text()


def test_partial_recovery_keeps_complete_events():
    out = pl.parse_vlm_output(RAW)
    assert out["status"] == "partial", out
    assert out["recovered"] == 7, out
    assert out["truncated_tail"] is True
    assert all("observed_action" in e and "start_s" in e for e in out["events"])


def test_guard_marks_generic_uncertainty():
    out = pl.parse_vlm_output(RAW)
    metas = [{"frame": i, "src_frame": i * 33, "t": round(i * 33 / 25, 2), "state": "valid",
              "raw": {"score": 0.9, "bbox": [0, 0, 10, 10]}, "clean": {"bbox": [0, 0, 10, 10], "area": 50, "fill": 0.5}}
             for i in range(10)]
    times = [m["t"] for m in metas]
    eg = pl.evidence_guard(out["events"], metas, times)
    assert eg["summary"]["events"] == 7
    assert eg["summary"]["ok"] == 0                      # 原文 uncertainty 全是"看不清"
    assert all("uncertainty_generic" in e["guard_flags"] for e in eg["events"])


def test_bare_object_and_empty_array():
    obj = '{"start_s": 0.0, "end_s": 1.0, "observed_action": "起跑", "evidence_frames": [0],' \
          ' "target_visibility": "clear", "ball_state": "no_ball_visible", "uncertainty": ""}'
    assert pl.parse_vlm_output(obj)["status"] == "complete"
    assert pl.parse_vlm_output("[]")["status"] == "failed"


if __name__ == "__main__":
    test_partial_recovery_keeps_complete_events()
    test_guard_marks_generic_uncertainty()
    test_bare_object_and_empty_array()
    print("all parse-recovery tests passed")
