"""Build a static top-down viewer from measured runs and optional ROS map metadata."""

import argparse
import base64
import csv
from html import escape
import json
from pathlib import Path


def paths(poses, episode, background=None):
    gx, gy = episode["goal_xy"]
    sx, sy, _ = episode["start_xyyaw"]
    radius = episode.get("goal_radius_m", 0.3)
    points = [(sx, sy), (gx - radius, gy - radius), (gx + radius, gy + radius)]
    points += [(x, y) for _, trace in poses for x, y in trace]
    lx, hx = min(p[0] for p in points) - 0.6, max(p[0] for p in points) + 0.6
    ly, hy = min(p[1] for p in points) - 0.6, max(p[1] for p in points) + 0.6
    w, h = hx - lx, hy - ly
    out = [f'<svg viewBox="{lx} {-hy} {w} {h}" aria-label="Top-down navigation trajectory">']
    if background:
        source, ox, oy, iw, ih = background
        out.append(f'<image href="{source}" x="{ox}" y="{-oy - ih}" width="{iw}" height="{ih}"/>')
    out.append(f'<circle cx="{gx}" cy="{-gy}" r="{radius}" fill="#34d399" opacity=".35"/>')
    out.append(f'<circle cx="{sx}" cy="{-sy}" r=".055" fill="#fbbf24"/>')
    colors = ("#38bdf8", "#f87171", "#a78bfa", "#f59e0b", "#34d399")
    legend = []
    for i, (name, trace) in enumerate(poses):
        color = colors[i % len(colors)]
        listing = " ".join(f"{x:.5f},{-y:.5f}" for x, y in trace)
        x, y = trace[-1]
        out.append(
            f'<polyline points="{listing}" fill="none" stroke="{color}" '
            'stroke-width="2" vector-effect="non-scaling-stroke"/>'
        )
        out.append(f'<circle cx="{x}" cy="{-y}" r=".045" fill="{color}"/>')
        legend.append(f'<li style="color:{color}">{escape(name)}</li>')
    out.append("</svg><ul>" + "".join(legend) + "</ul>")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--episodes", type=Path, nargs="+", required=True)
    p.add_argument("--map", nargs=2, action="append", metavar=("SCENE", "YAML"), default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-jobs", nargs="*", default=None)
    p.add_argument("--audit-summary", type=Path)
    args = p.parse_args()
    audit = {}
    if args.audit_summary:
        audit = {
            str(r["slurm_job_id"]): r for r in json.loads(args.audit_summary.read_text())["runs"]
        }
    recordings = {}
    maps = {}
    for scene, path in args.map:
        import yaml
        from PIL import Image

        path = Path(path)
        cfg = yaml.safe_load(path.read_text())
        ox, oy, yaw = cfg["origin"]
        if yaw != 0:
            raise ValueError("Rotated occupancy maps are not supported")
        raster = path.parent / cfg["image"]
        with Image.open(raster) as im:
            iw, ih = (d * cfg["resolution"] for d in im.size)
        source = "data:image/png;base64," + base64.b64encode(raster.read_bytes()).decode()
        maps[scene] = (source, ox, oy, iw, ih)
    for pose in sorted(args.runs.glob("*/*/pose.csv")):
        job = pose.parent.name.rsplit("-", 1)[-1]
        if args.include_jobs is not None and job not in args.include_jobs:
            continue
        meta = pose.with_name("result.json")
        if not meta.is_file():
            continue
        data = json.loads(meta.read_text())
        with pose.open(newline="") as f:
            trace = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
        if trace:
            row = audit.get(job)
            reason = row["end_reason"] if row else data["stop_reason"]
            if row and not row["valid_run"]:
                reason += " (無効・採点外)"
            label = f"{pose.parent.parent.name} / seed {data['seed']} / {job} / {reason}"
            recordings.setdefault(data["episode"], []).append((label, trace))
    blocks = []
    sources = []
    for episode_file in args.episodes:
        doc = json.loads(episode_file.read_text())
        for e in doc["episodes"]:
            group = recordings.get(e["id"])
            if group:
                title = escape(e["id"] + " — " + e["text"])
                chart = paths(group, e, maps.get(e["scene"]))
                blocks.append(f"<section><h2>{title}</h2>{chart}</section>")
        if "dataset" in doc:
            d = doc["dataset"]
            sources.append(escape(f"{d['title']} / {d['scene']}: {d['source']} ({d['license']})"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(blocks) or "<p>計測済みの軌跡はありません。</p>"
    args.out.write_text(
        f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RVLN Isaac trajectories</title><style>
body {{background:#101828;color:#f1f5f9;font:16px system-ui;
max-width:960px;margin:2em auto;padding:0 1em}}
section {{margin-block:2em}} svg {{display:block;background:#334155;width:100%;max-height:580px}}
h2 {{font-size:1.1rem}} li {{margin:.3em 0}}
</style><h1>RVLN Isaac — 実測軌跡</h1>
<p>黄点: 開始 / 緑円: ゴール領域 / 軌跡と終点: 実測 ground truth</p>
{body}<footer>{"<br>".join(sources)}</footer></html>\n""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
