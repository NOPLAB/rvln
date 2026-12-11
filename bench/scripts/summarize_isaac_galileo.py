"""Summarize measured RVLN closed-loop runs and keep blocked cells unscored."""

import argparse
import json
from pathlib import Path
from statistics import mean


def end_reason(data):
    reason = data["stop_reason"]
    if reason == "isaac_error" or data.get("isaac_errors"):
        return "isaac_error"
    if (
        data.get("error")
        or data["container_exit"] != 0
        or reason in {"error", "harness_error"}
        or data["path_length_m"] is None
        or data["steps"] <= 0
    ):
        return "harness_error"
    return {"goal_radius": "goal_reached", "timeout": "legacy_time_limit"}.get(reason, reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", nargs="+", required=True)
    args = p.parse_args()
    models = json.loads(args.models.read_text())
    runs = []
    for path in sorted(args.runs.glob("*/*/result.json")):
        job = path.parent.name.rsplit("-", 1)[-1]
        if job not in args.jobs:
            continue
        model = path.parent.parent.name
        data = json.loads(path.read_text())
        data.update(
            slurm_job_id=int(job),
            model=model,
            scene="corridor" if data["episode"] == "c01" else "galileo",
        )
        contacts = path.with_name("contacts.json")
        if contacts.is_file():
            raw = json.loads(contacts.read_text())
            data["contact_onsets"] = raw["collisions"]
            data["contact_obstacles"] = raw["obstacles"]
            data["contact_receive_errors"] = raw["receive_errors"]
        else:
            data["contact_onsets"] = None
        # A monolithic Galileo collider cannot distinguish floor contact from obstacles.
        data["obstacle_collisions"] = (
            data["contact_onsets"] if data["scene"] == "corridor" else None
        )
        rc = path.with_name("container_exit.txt")
        data["container_exit"] = int(rc.read_text()) if rc.is_file() else None
        data["end_reason"] = end_reason(data)
        data["valid_run"] = data["end_reason"] in {
            "goal_reached",
            "action_limit",
            "model_stop",
            "sim_time_limit",
            "wall_time_limit",
            "legacy_time_limit",
        }
        runs.append(data)
    columns = (
        "モデル",
        "シーン",
        "n",
        "SR",
        "SPL",
        "経路 m",
        "最終距離 m",
        "衝突/走行",
        "生 contact/走行",
        "推論 ms",
        "Timeout",
    )
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    cells = []

    def summarize(group, key):
        values = [r[key] for r in group]
        return mean(values) if values and None not in values else None

    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    for model, meta in models.items():
        if model == "mbra":
            continue
        for scene in ("corridor", "galileo"):
            group = [
                r for r in runs if r["model"] == model and r["scene"] == scene and r["valid_run"]
            ]
            lat = [x for r in group for x in r["latencies_ms"]]
            cell = dict(
                model=model,
                scene=scene,
                n_runs=len(group),
                success_rate=summarize(group, "success"),
                spl=summarize(group, "spl"),
                mean_path_length_m=summarize(group, "path_length_m"),
                mean_final_distance_m=summarize(group, "final_distance_m"),
                mean_obstacle_collisions=summarize(group, "obstacle_collisions"),
                mean_raw_contact_onsets=summarize(group, "contact_onsets"),
                mean_inference_ms=mean(lat) if lat else None,
                n_timeouts=sum(r["timeout"] for r in group) if group else None,
            )
            cells.append(cell)
            stats = [meta["label"], scene, str(cell["n_runs"])]
            stats += [fmt(v) for _, v in list(cell.items())[3:-1]]
            stats.append(str(cell["n_timeouts"]) if group else "—")
            lines.append("| " + " | ".join(stats) + " |")
    args.out.mkdir(parents=True, exist_ok=True)
    data = {"schema": 1, "models": models, "groups": cells, "runs": runs}
    (args.out / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"{len(runs)} recorded, {sum(r['valid_run'] for r in runs)} scored")


if __name__ == "__main__":
    main()
