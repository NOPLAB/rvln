"""Isaac implementation of the RVLN robot simulation commands."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaac_rvln.robot import CAMERA_OFFSET_M, WHEEL_RADIUS_M, WHEEL_SEPARATION_M


RVLN_DEFAULTS = {
    "wheel_radius": WHEEL_RADIUS_M,
    "wheel_separation": WHEEL_SEPARATION_M,
    "camera_offset": CAMERA_OFFSET_M,
    "robot_name": "raspicat",
    "robot_prim_path": "/World/Raspicat",
    "camera_prim_path": "/World/RVLN_Camera",
    "node_name": "isaac_rvln_bridge",
}


def prepare(args) -> dict:
    from isaac_rvln.robot import prepare_robot

    return prepare_robot(args.description_root, args.out)


def register(commands: argparse._SubParsersAction) -> None:
    rvln = commands.add_parser("rvln", help="run the Isaac ROS 2 robot bridge")
    from usim.runtime_cli import add_arguments, register_world, run

    add_arguments(rvln, defaults=RVLN_DEFAULTS)
    rvln.set_defaults(handler=run, backend="isaacsim")
    register_world(commands)

    robot = commands.add_parser("prepare-robot", help="prepare the pinned Raspicat URDF")
    robot.add_argument("--description-root", type=Path, required=True)
    robot.add_argument("--out", type=Path, required=True)
    robot.set_defaults(handler=prepare)
