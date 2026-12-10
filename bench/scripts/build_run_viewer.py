"""Build docs/bench/run_viewer.html from recorded RVLN benchmark results."""

from pathlib import Path
import json
import math
from html import escape
from xml.etree import ElementTree as ET

repo = Path(__file__).resolve().parents[2]
results = repo / "bench" / "results"
scores = json.loads((results / "live_contacts_spl_2026-09-25.json").read_text())
episodes = scores["episodes"]
assert len(episodes) == 23 == len({(e["model"], e["id"]) for e in episodes})
names = {
    "omnivla_edge": "OmniVLA-edge",
    "asyncvla": "AsyncVLA",
    "navila": "NaVILA",
    "navida": "NaVIDA",
    "omnivla": "OmniVLA-original",
    "movla": "MoVLA Stage A",
}
assert set(names) == {e["model"] for e in episodes}
summary = []
for m, label in names.items():
    es = [e for e in episodes if e["model"] == m]
    (group,) = [g for g in scores["groups"] if g["model"] == m]
    n = len(es)
    arrived = sum(e["success"] for e in es)
    touched = sum(e["had_collision"] for e in es)
    assert (
        n == group["episodes"]
        and math.isclose(arrived / n, group["success_rate"]["mean"])
        and math.isclose(touched / n, group["collision_episode_rate"]["mean"])
    )
    summary.append(
        f'<tr><th scope="row">{label}{" <small>別条件</small>" if m == "movla" else ""}</th>'
        f"<td>{arrived}/{n}</td>"
        f"<td>{touched}/{n}</td>"
        f"<td>{group['spl']['mean']:.3f}</td></tr>"
    )
body = []
for m, label in names.items():
    for e in sorted((v for v in episodes if v["model"] == m), key=lambda v: v["id"]):
        body.append(
            f'<tr><th scope="row">{label}</th><td>{escape(e["id"])}</td>'
            f"<td>{'到達' if e['success'] else '未到達'}</td>"
            f"<td>{e['collisions']}</td>"
            f"<td>{e['final_distance_m']:.2f} m</td>"
            f"<td>{e['travel_m']:.2f} m</td><td>{e['elapsed_sec']:.1f} s</td></tr>"
        )
traces = []
trace_dir = results / "isaac_omnivla_edge_c01_2026-09-29"
for file, label, color in [
    ("slurm-2977.json", "Slurm 2977", "#905522"),
    ("uv-env.json", "9/29 固定環境", "#007069"),
]:
    e = json.loads((trace_dir / file).read_text())
    tr = e["trace"]
    assert (
        e["pose_source"] == "isaac_ground_truth"
        and e["model"] == "omnivla_edge"
        and e["id"] == "c01"
        and e["stop_reason"] == "timeout"
    )
    assert all(math.isfinite(p[k]) for p in tr for k in ("t_sec", "x", "y")) and all(
        a["t_sec"] <= b["t_sec"] for a, b in zip(tr, tr[1:])
    )
    assert (
        abs(
            math.hypot(tr[-1]["x"] - e["goal_xy"][0], tr[-1]["y"] - e["goal_xy"][1])
            - math.hypot(
                e["final_odom_xy"][0] - e["goal_xy"][0], e["final_odom_xy"][1] - e["goal_xy"][1]
            )
        )
        < 0.001
    )
    traces.append(
        {
            "name": label,
            "color": color,
            "points": [[p[k] for k in ("t_sec", "x", "y")] for p in tr],
            "goal": e["goal_xy"],
            "start": e["start_xyyaw"][:2],
        }
    )
assert traces[0]["goal"] == traces[1]["goal"] and traces[0]["start"] == traces[1]["start"]
world = ET.parse(repo / "bench" / "worlds" / "corridor.world")
scale = 152


def X(x):
    return 66 + (x + 0.65) * scale


def Y(y):
    return 192 - y * scale


paths = []
for m in world.findall("./world/model"):
    shape = m.find("./link/collision/geometry/box/size")
    if shape is None:
        continue
    x, y, *_ = map(float, m.findtext("pose").split())
    w, h, *_ = map(float, shape.text.split())
    paths.append(
        f'<rect x="{X(x - w / 2):.3f}" y="{Y(y + h / 2):.3f}" width="{w * scale:.3f}"'
        f' height="{h * scale:.3f}"'
        f' fill="{"#a84434" if m.get("name") == "red_marker" else "#b2baba"}" opacity=".66"/>'
    )
for i in range(4):
    x = X(i)
    paths.append(
        f'<line x1="{x}" x2="{x}" y1="48" y2="332" stroke="#dae2e1"/>'
        f'<text x="{x}" y="354" text-anchor="middle">{i}</text>'
    )
for y in [-0.5, 0, 0.5]:
    j = Y(y)
    paths.append(
        f'<line x1="66" x2="698" y1="{j}" y2="{j}" stroke="#dae2e1"/>'
        f'<text x="58" y="{j + 4}" text-anchor="end">{y:g}</text>'
    )
for i, tr in enumerate(traces):
    points = " ".join(f"{X(x):.2f},{Y(y):.2f}" for _, x, y in tr["points"])
    _, xe, ye = tr["points"][-1]
    end_marker = f'<circle cx="{X(xe):.2f}" cy="{Y(ye):.2f}" r="5" fill="{tr["color"]}"/>'
    paths.append(
        f'<polyline data-trace="{i}" points="{points}" fill="none" stroke="{tr["color"]}"'
        f' stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>'
        f""
        f'{end_marker}<circle id="cursor{i}" r="7" stroke="{tr["color"]}"'
        f' stroke-width="2.5" fill="#fff" visibility="hidden"/>'
    )
for label, pt, cl in [
    ("開始", traces[0]["start"], "#46565a"),
    ("目標", traces[0]["goal"], "#614b91"),
]:
    u, v = X(pt[0]), Y(pt[1])
    paths.append(
        f'<circle cx="{u}" cy="{v}" r="8" stroke="{cl}" stroke-width="2" fill="none"/>'
        f'<text x="{u}" y="{v + 26}" text-anchor="middle" fill="{cl}">{label}</text>'
    )
legend = []
for tr in traces:
    t, x, y = tr["points"][-1]
    gx, gy = tr["goal"]
    legend.append(
        f'<span style="--line:{tr["color"]}">{tr["name"]}：{t:.1f} 秒で打ち切り・残り '
        f"{math.hypot(x - gx, y - gy):.2f} m</span>"
    )
js = (
    "const runs=DATA;const s=do"
    "cument.querySelector('#slider'),o=document.querySelector('#time');function "
    "draw(){const t=Number(s.value);o.textContent=t.toFixed(2)+' s';"
    "runs.forEach((r,i)=>{const p=r.points;let j=p.findIndex(v=>v[0]>=t);"
    "if(j<0)j=p.length-1;const "
    "b=p[j],a=p[Math.max(0,j-1)],f=b[0]===a[0]?0:Math.min(1,(t-a[0])/(b[0]-a[0]));"
    "const c=document.querySelector('#cursor'+i);"
    "c.setAttribute('cx',66+(a[1]+f*(b[1]-a[1])+.65)*152);"
    "c.setAttribute('cy',192-(a[2]+f*(b[2]-a[2]))*152);"
    "c.setAttribute('visibility','visible');});}s.addEventListener('input',draw);"
    "draw();"
).replace("DATA", json.dumps(traces, separators=(",", ":")))
html = (
    '<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" '
    'content="width=device-width,initial-scale=1"><title>RVLN | 走行ベンチマーク</title>'
    "<style>\n"
    ':root{color-scheme:light;font-family:"Hiragino Sans","Yu '
    'Gothic",Meiryo,sans-serif;color:#142e32;background:#f1f5f4}'
    "*{box-sizing:border-box}body{margin:0}main{max-width:1020px;padding:26px "
    "clamp(14px,4vw,46px) 44px;margin:auto}header{border-bottom:1px solid #bacccb;"
    "padding-bottom:14px;margin-bottom:22px}h1{font-size:clamp(25px,4vw,39px);"
    "margin:5px 0}h2{font-size:19px;margin:0 0 6px}p{line-height:1.65;margin:4px 0 "
    "12px}.kicker{font:700 12px monospace;color:#176b64;letter-spacing:.09em}"
    ".hint,small{color:#455c60;font-size:.85em}.sheet{background:#fff;border:1px "
    "solid #cad9d7;padding:clamp(10px,3vw,22px);margin:14px 0 26px;"
    "border-radius:6px;overflow:auto}table{width:100%;border-collapse:collapse;"
    "text-align:left;font-variant-numeric:tabular-nums}td,th{padding:9px;"
    "border-bottom:1px solid #e0e8e7;white-space:nowrap}thead{background:#ecf3f1}"
    "a{color:#006d61}summary{cursor:pointer;margin:14px 0}svg{display:block;"
    "width:100%;height:auto;background:#fbfdfc;font:13px monospace;color:#455c60}"
    ".legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:.86em}.legend "
    "span:before{content:'';display:inline-block;width:16px;border-top:3px solid "
    "var(--line);vertical-align:middle;margin-right:6px}.scrub{display:flex;"
    "flex-wrap:wrap;align-items:center;gap:10px;margin:10px 0}.scrub "
    "input{accent-color:#007069;flex:1;min-width:110px}.scrub output{min-width:6ch;"
    "font:700 14px monospace}su"
    "mmary:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid "
    "#007069;outline-offset:4px}\n"
    '</style><main><header><div class="kicker">RVLN / RECORDED RUNS</div><h1>'
    "走行ベンチマーク</h1><p>Gazebo の6モデル比較と、Isaac Sim の記録済み俯瞰軌跡。</p></header>\n"
    '<section class="sheet"><h2>01 · 廊下 c01 を上から見る</h2><p class="hint">Isaac Sim / '
    "OmniVLA-edge。記録された車体中心の座標を描画。壁とマーカーの配置は c01 のシーン定義。横軸・縦軸は同じ縮尺。</p><svg "
    'viewBox="0 0 740 375" role="img" aria-label="OmniVLA-edge '
    '2走行の俯瞰軌跡。どちらも目標まで約1.3メートルを残して停止した。"><text x="15" y="32">y (m)</text><text '
    'x="682" y="354">x (m)</text>MAP</svg><div class="legend">LEGEND</div><div '
    'class="scrub"><label for="slider">経過時間</label><input id="slider" type="range" '
    'min="0" max="26.17" step=".01" value="0"><output id="time" for="slider">0.00 '
    's</output></div><p class="hint">白抜き丸は指定時刻、塗りつぶし丸は走行終了点。この2走行は下の Gazebo '
    "23走行とは別の統合試験です。</p></section>\n"
    '<section class="sheet"><h2>02 · Gazebo / 2026-09-25</h2><p class="hint">'
    "各走行の位置時系列は集計JSONに含まれていないため、この23走行の軌跡は描いていません。</p><table><thead><tr><th>"
    "モデル</th><th>到達</th><th>接触あり</th><th>SPL</th></tr></thead><tbody>"
    "SUMMARY</tbody></table><details><summary>全23走行の結果を表示</summary><table><thead>"
    "<tr><th>モデル</th><th>ルート</th><th>結果</th><th>接触件数</th><th>残距離</th><th>移動距離</th>"
    '<th>時間</th></tr></thead><tbody>ROWS</tbody></table></details><p class="hint">'
    "MoVLA Stage A は定型指示の別条件。各条件は少数試行です。<a "
    'href="https://github.com/N'
    'OPLAB/rvln/blob/main/docs/bench/VLN_CONTACT_SPL_2026-09-25.md">比較元</a> · <a '
    'href="https://github.com/NOPLAB/rvln/blob/main/bench/ISAAC.md">Isaac 試験記録</a>'
    "</p></section></main><script>SCRIPT</script></html>"
)
for key, val in [
    ("MAP", "".join(paths)),
    ("LEGEND", "".join(legend)),
    ("SUMMARY", "".join(summary)),
    ("ROWS", "".join(body)),
    ("SCRIPT", js),
]:
    html = html.replace(key, val)
(repo / "docs" / "bench" / "run_viewer.html").write_text(html)
print(
    f"{len(names)} models / {len(episodes)} Gazebo episodes; "
    f"{len(traces)} Isaac trajectories, samples: {[len(r['points']) for r in traces]}"
)
