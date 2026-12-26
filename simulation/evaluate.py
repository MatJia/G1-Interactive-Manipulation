"""从统一 API 的逐次报告生成离线 CSV，不加载仿真器或上传数据。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def rows(root):
    files = sorted((root / "skills").glob("*.json"))
    files += sorted((root / "pickup").glob("*/result.json"))
    for path in files:
        report = json.loads(path.read_text(encoding="utf-8"))
        if "results" not in report or report.get("status") == "running":
            continue
        results = report["results"]
        feedback = {step["skill"]: step.get("data") or {} for step in results}
        nav = feedback.get("navigate", {})
        samples = report.get("hold_2s_N", [])
        yield {
            "run": path.relative_to(root).as_posix(),
            "scene": report["scene"],
            "mode": report.get("mode", "local"),
            "status": report["status"],
            "actions": " ".join(r["skill"] for r in results),
            "failed_skill": next((r["skill"] for r in results if r["status"] == "failed"), ""),
            "action_wall_s": round(sum(r["elapsed_s"] for r in results), 3),
            "estimated_goal_error_m": nav.get("goal_error_m"),
            "estimated_clearance_m": nav.get("estimated_clearance_m"),
            "table_rms_px": feedback.get("observe", {}).get("table_rms_px"),
            "wrist_error_m": feedback.get("reach_object", {}).get("error_m"),
            "min_finger_N": min((min(s[:3]) for s in samples), default=None),
            "peak_shelf_N_during_hold": max((s[3] for s in samples), default=None),
            "hold_samples": len(samples),
            "hand_rise_m": report.get("hand_rise_m"),
            "return_error_m": report.get("return_error_m"),
        }


def export(root=ROOT):
    records = list(rows(root))
    if not records:
        raise SystemExit("No completed skill reports")
    target = root / "skill_runs.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} runs -> {target}")


if __name__ == "__main__":
    export()
