"""Generate Galileo episode definitions and audit map clearance and geodesics."""

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import yaml


def shortest(grid, start, goal, radius, res, origin):
    ny, nx = grid.shape
    ox, oy = origin
    x, y = start
    begin = ny - 1 - math.floor((y - oy) / res), math.floor((x - ox) / res)

    def center(r, c):
        return ox + (c + 0.5) * res, oy + (ny - r - 0.5) * res

    def h(rc):
        return max(0.0, math.dist(center(*rc), goal) - radius)

    assert grid[begin], (start, begin)
    costs = {begin: math.dist(start, center(*begin))}
    queue = [(h(begin) + costs[begin], costs[begin], begin)]
    while queue:
        _, distance, rc = heapq.heappop(queue)
        if distance != costs[rc]:
            continue
        if h(rc) == 0:
            return distance
        r, c = rc
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < ny and 0 <= nc < nx and grid[nr, nc]):
                continue
            if dr and dc and not (grid[r, nc] and grid[nr, c]):
                continue
            new = (nr, nc)
            candidate = distance + math.hypot(dr, dc) * res
            if candidate < costs.get(new, math.inf):
                costs[new] = candidate
                heapq.heappush(queue, (candidate + h(new), candidate, new))
    raise ValueError(f"Unreachable: {start} -> {goal}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map_yaml", type=Path)
    p.add_argument("rig", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cfg = yaml.safe_load(args.map_yaml.read_text())
    assert cfg["mode"] == "trinary" and cfg["negate"] == 0 and cfg["origin"][2] == 0
    raster = args.map_yaml.parent / cfg["image"]
    with Image.open(raster) as img:
        free = 1 - np.asarray(img.convert("L"), dtype=float) / 255 < cfg["free_thresh"]
    res = cfg["resolution"]
    origin = cfg["origin"][:2]
    # Include the pixel circumradius rather than treating obstacles as points.
    clearance = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * res - res / math.sqrt(2)
    grid = clearance >= 0.3
    rig = np.loadtxt(args.rig)[:, 1:3]
    routes = [
        (
            "g01",
            [1.685914284, 2.381952283, 3.0993086736723763],
            [-0.38911208, 2.428493262],
            "Go straight between the purple crates and the green-labeled pallet. "
            "Stop facing the dark shutter once both stacks are behind you.",
        ),
        (
            "g02",
            [-2.692374942, 5.117170337, -0.03364412466018706],
            [0.45, 5.01],
            "Follow the white line along the left wall. "
            "Stop in the open aisle before the purple crates on the right.",
        ),
        (
            "g03",
            [-2.099765547, 0.124947106, -0.07891310897716937],
            [1.1, -0.11],
            "Go straight across the open floor toward the white wheeled robot. "
            "Stop on the floor in front of it without touching it.",
        ),
        (
            "g04",
            [-3.59, 2.47, 0.0],
            [0.45, 2.47],
            "Go straight between the purple crates on the left and the tall boxes on the right. "
            "Stop in the open aisle just beyond the stacks.",
        ),
    ]
    episodes = []
    for eid, start, goal, text in routes:
        distance = shortest(grid, start[:2], goal, 0.5, res, origin)
        sample = np.linspace(start[:2], goal, 401)
        cr = (sample - origin) / res
        col = np.floor(cr[:, 0]).astype(int)
        row = grid.shape[0] - 1 - np.floor(cr[:, 1]).astype(int)
        min_clear = float(clearance[row, col].min() - res / math.sqrt(2))
        assert min_clear >= 0.3, (eid, min_clear)
        trajectory_dist = np.linalg.norm(sample[:, None, :] - rig[None, :, :], axis=2).min(axis=1)
        print(
            eid,
            "shortest_m",
            distance,
            "minimum_clearance_m",
            min_clear,
            "rig_departure_max_m",
            trajectory_dist.max(),
        )
        episodes.append(
            dict(
                id=eid,
                scene="galileo",
                start_xyyaw=start,
                goal_xy=goal,
                goal_yaw=start[2],
                goal_radius_m=0.5,
                text=text,
                shortest_m=round(distance, 6),
                min_straight_clearance_m=round(min_clear, 3),
                max_capture_route_offset_m=round(float(trajectory_dist.max()), 3),
            )
        )
    dataset = dict(
        title="NVIDIA PhysicalAI-Robotics-NuRec",
        scene="nova_carter-galileo",
        source="https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec",
        revision="eadf6816a63fd5b2a66cc1066b5369b6bd44ae06",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        world="particle_sh_optimized.usdz",
        map="occupancy_map.yaml",
        map_image_sha256=hashlib.sha256(raster.read_bytes()).hexdigest(),
        map_resolution_m=res,
        map_origin_xy=origin,
        inflation_m=0.3,
        shortest_path="8-connected A* to a free goal-region cell; no corner cutting",
    )
    args.out.write_text(
        json.dumps(dict(schema=1, dataset=dataset, episodes=episodes), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
