"""Run a metric primitive policy against an isolated usim Isaac Raspicat."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import threading
import time

from PIL import Image
from bench.navida_step import angle_delta, decode_action
from usim.bridges.ros_runtime import load_ros_python
from usim.simulation import SimulationConfig
from usim_isaacsim import IsaacSimulator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("episode")
    p.add_argument("world", type=Path)
    p.add_argument("urdf", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--max-sim-seconds", type=float, default=120)
    p.add_argument("--capture-goal", action="store_true")
    p.add_argument("--rgbd", action="store_true", help="pass timestamp-matched depth to policy")
    p.add_argument("--waypoint-pd", action="store_true", help="use RVLN waypoint controller")
    args = p.parse_args()
    if args.waypoint_pd:
        from rvln_edge.waypoint_pd import PathPoint, WaypointPD

        controller = WaypointPD(max_v=0.2, max_w=0.45)
    else:
        controller = None
    assert os.listdir("/sys/class/net") == ["lo"], "Requires network-none Docker"
    assert os.environ["ROS_LOCALHOST_ONLY"] == "1"
    e = next(
        e for e in json.loads(args.episodes.read_text())["episodes"] if e["id"] == args.episode
    )
    galileo = e["scene"] == "galileo"
    x, y, yaw = e["start_xyyaw"]
    if args.capture_goal:
        x, y = e["goal_xy"]
        yaw = e.get("goal_yaw", yaw)
    cfg = SimulationConfig(
        world=args.world,
        robot_urdf=args.urdf,
        headless=True,
        real_time=True,
        max_seconds=0,
        initial_position=(x, y, 0.13 if galileo else 0.02),
        initial_yaw=yaw,
        base_link="base_footprint",
        wheel_radius=0.0762,
        wheel_separation=0.27918,
        left_joint="left_wheel_joint",
        right_joint="right_wheel_joint",
        camera_enabled=True,
        camera_width=640,
        camera_height=480,
        camera_hz=8,
        camera_offset=(0.1, 0.032, 0.2195),
    )
    load_ros_python()
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image as RosImage
    from std_srvs.srv import SetBool

    rclpy.init()
    node = rclpy.create_node("rvln_isolated_benchmark")
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    motor = node.create_client(SetBool, "/motor_power")
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    pose = None
    pose_wall = 0.0
    rgb = None
    rgb_wall = 0.0
    depth = {}
    clock = 0.0
    length = 0.0
    recording = False
    t0 = 0.0
    pose_file = (args.out / "pose.csv").open("w", newline="", buffering=1)
    cmd_file = (args.out / "cmd.csv").open("w", newline="", buffering=1)
    poses, commands = csv.writer(pose_file), csv.writer(cmd_file)
    poses.writerow(["t", "x", "y", "yaw"])
    commands.writerow(["t", "v", "w"])

    def on_pose(msg):
        nonlocal pose, pose_wall, length
        pt, q = msg.pose.position, msg.pose.orientation
        a = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        new = (pt.x, pt.y, a)
        if recording and pose is not None:
            length += math.dist(pose[:2], new[:2])
            poses.writerow([clock - t0, *new])
        pose = new
        pose_wall = time.monotonic()

    def on_rgb(msg):
        nonlocal rgb, rgb_wall
        if (msg.encoding, msg.width, msg.height, msg.step) != ("rgb8", 640, 480, 1920):
            raise ValueError(
                f"Unexpected RGB encoding/shape: {msg.encoding} {msg.width}x{msg.height}"
            )
        rgb = msg
        rgb_wall = time.monotonic()

    def on_clock(msg):
        nonlocal clock
        clock = msg.clock.sec + 1e-9 * msg.clock.nanosec

    node.create_subscription(PoseStamped, "/sim/ground_truth_pose", on_pose, qos)

    def stamp(msg):
        return msg.header.stamp.sec, msg.header.stamp.nanosec

    def on_depth(msg):
        if (msg.encoding, msg.width, msg.height, msg.step, msg.is_bigendian) != (
            "32FC1",
            640,
            480,
            2560,
            0,
        ):
            raise ValueError("Unexpected depth encoding or layout")
        depth[stamp(msg)] = msg
        if len(depth) > 24:
            del depth[next(iter(depth))]

    node.create_subscription(RosImage, "/camera/color/image_raw", on_rgb, qos)
    if args.rgbd:
        node.create_subscription(RosImage, "/camera/depth/image_raw", on_depth, qos)
    node.create_subscription(Clock, "/clock", on_clock, qos)
    stop = threading.Event()
    errors = []

    def simulate():
        try:
            IsaacSimulator(
                contact_out=args.out / "contacts.json",
                **(
                    {"gaussian_tonemapping": True, "gaussian_sorting": "rayHitDistance"}
                    if galileo
                    else {}
                ),
            ).run(cfg, stop=stop)
        except BaseException as exc:
            errors.append(repr(exc))

    thread = threading.Thread(target=simulate, daemon=True)
    thread.start()
    last_cmd = 0.0

    def tick(v=0.0, w=0.0):
        nonlocal last_cmd
        rclpy.spin_once(node, timeout_sec=0.025)
        now = time.monotonic()
        if errors or not thread.is_alive():
            raise RuntimeError(f"Isaac exited: {errors}")
        if now - last_cmd >= 0.05:
            msg = Twist()
            if now - pose_wall < 0.5:
                msg.linear.x, msg.angular.z = v, w
            pub.publish(msg)
            last_cmd = now
            if recording:
                commands.writerow([clock - t0, msg.linear.x, msg.angular.z])

    def wait(pred, seconds, label):
        end = time.monotonic() + seconds
        while not pred():
            if time.monotonic() >= end:
                raise TimeoutError(label)
            tick()

    def save_rgb(path):
        Image.frombytes("RGB", (640, 480), bytes(rgb.data)).save(path)

    latencies = []
    reason = "action_limit"
    error = None
    start = None
    capture_done = False
    wall_limit = None
    try:
        wait(lambda: rgb is not None and pose is not None and clock >= 2, 360, "RGB/pose startup")
        if args.capture_goal:
            save_rgb(args.out / "goal.png")
            capture_done = True
        else:
            wait(
                lambda: motor.service_is_ready() and pub.get_subscription_count(),
                10,
                "simulated motor service and command subscriber",
            )
            enabled = motor.call_async(SetBool.Request(data=True))
            wait(enabled.done, 10, "simulated motor enable")
            if not enabled.result().success:
                raise RuntimeError(f"Simulator rejected motor enable: {enabled.result().message}")
            print("SIM_MOTOR_ENABLED", enabled.result().message, flush=True)
            start = pose
            t0 = clock
            recording = True
            wall_limit = time.monotonic() + 330
            poses.writerow([0, *pose])
            for i in range(args.max_actions):
                if clock - t0 >= args.max_sim_seconds or time.monotonic() >= wall_limit:
                    reason = "timeout"
                    break
                threshold = time.monotonic()
                wait(
                    lambda: rgb_wall > threshold and (not args.rgbd or stamp(rgb) in depth),
                    15,
                    "fresh RGB/RGB-D observation",
                )
                target = args.out / f"request-{i:03}"
                save_rgb(target.with_suffix(".png"))
                if args.rgbd:
                    target.with_suffix(".depth").write_bytes(bytes(depth[stamp(rgb)].data))
                payload = {
                    "seed": args.seed,
                    "instruction": e["text"],
                    "pose_xyyaw": pose,
                    "velocity_vw": [0, 0],
                }
                target.with_suffix(".tmp").write_text(json.dumps(payload))
                target.with_suffix(".tmp").replace(target.with_suffix(".json"))
                response = args.out / f"response-{i:03}.json"
                wait(response.is_file, 60, "policy response")
                ret = json.loads(response.read_text())
                if "error" in ret:
                    raise RuntimeError(ret["error"])
                latencies.append(ret["inference_ms"])
                print(i, ret, flush=True)
                if controller is not None:
                    points = [PathPoint(*values) for values in ret["embedding"]]
                    if not points or any(
                        not all(map(math.isfinite, values)) for values in ret["embedding"]
                    ):
                        raise ValueError("Invalid waypoint chunk")
                    cmd = controller.compute(path=points)
                    drive_until = clock + 0.5
                    drive_deadline = time.monotonic() + 5
                    while clock < drive_until:
                        if time.monotonic() > drive_deadline:
                            raise TimeoutError("waypoint command deadline")
                        tick(cmd.linear, cmd.angular)
                    # The waypoint model has no stop token; use the goal-radius evaluator.
                    if math.dist(pose[:2], e["goal_xy"]) <= e.get("goal_radius_m", 0.3):
                        reason = "goal_radius"
                        break
                    continue
                action = decode_action(ret["embedding"][0])
                if not action.distance and not action.angle:
                    reason = "model_stop"
                    break
                px, py, pyaw = pose
                deadline = clock + 25
                wall_deadline = min(wall_limit, time.monotonic() + 60)
                while True:
                    now = time.monotonic()
                    remaining = action.distance - (
                        (pose[0] - px) * math.cos(pyaw) + (pose[1] - py) * math.sin(pyaw)
                    )
                    angle = angle_delta(pyaw + action.angle, pose[2])
                    if action.distance and remaining <= min(0.05, action.distance / 4):
                        break
                    if action.angle and abs(angle) <= min(0.035, abs(action.angle) / 4):
                        break
                    if clock >= deadline or now >= wall_deadline or now - pose_wall > 2:
                        raise TimeoutError("primitive motion deadline or stale ground-truth pose")
                    v = min(0.1, max(0.04, remaining)) if action.distance else 0.0
                    w = max(-0.35, min(0.35, 2 * angle)) if action.angle else 0.0
                    tick(v, w)
                settle = clock + 0.3
                wait(lambda: clock >= settle, 10, "post-actuation settling")
            settle = clock + 0.3
            wait(lambda: clock >= settle, 10, "final settling")
    except Exception as exc:
        reason = "timeout" if isinstance(exc, TimeoutError) else "error"
        error = repr(exc)
        print(error, flush=True)
    finally:
        recording = False
        pub.publish(Twist())
        stop.set()
        if not args.capture_goal or not capture_done:
            d = math.dist(pose[:2], e["goal_xy"]) if pose is not None and start else None
            success = d is not None and d <= e.get("goal_radius_m", 0.3)
            result = {
                "episode": args.episode,
                "seed": args.seed,
                "success": success,
                "spl": e["shortest_m"] / max(e["shortest_m"], length) if success else 0.0,
                "path_length_m": length if start else None,
                "final_distance_m": d,
                "steps": len(latencies),
                "latencies_ms": latencies,
                "stop_reason": reason,
                "timeout": reason == "timeout",
                "error": error,
                "start_xyyaw": start,
                "final_xyyaw": pose if start else None,
            }
            (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        pose_file.close()
        cmd_file.close()
        thread.join(timeout=30)
        node.destroy_node()
        rclpy.shutdown()
    if error or errors or thread.is_alive():
        raise RuntimeError(f"run error={error}, Isaac errors={errors}, alive={thread.is_alive()}")


if __name__ == "__main__":
    main()
