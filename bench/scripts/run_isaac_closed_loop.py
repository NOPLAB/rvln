"""Run a metric primitive policy against an isolated usim Isaac Raspicat."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import threading
import time


def motion_end(episode_sim, drive_sim, pose_age, sim_limit):
    """Prefer a health fault over a budget; use the selected simulated time base."""
    if pose_age > 2:
        raise TimeoutError(f"Ground-truth pose stale: age={pose_age:.3f}s")
    return (
        "sim_time_limit"
        if (episode_sim if drive_sim is None else drive_sim) >= sim_limit
        else None
    )


def primitive_turn_complete(error, target, *, evaluator):
    tolerance = min(math.radians(5), abs(target) / 3) if evaluator else min(0.035, abs(target) / 4)
    return abs(error) <= tolerance


def in_goal(pose, goal, radius):
    return math.dist(pose[:2], goal) <= radius


def command_due(armed, active, last_active, wall_elapsed):
    """Avoid queuing startup zeros; refresh armed commands in wall time."""
    return armed and (active != last_active or wall_elapsed >= 0.05)


def forward_tolerance(distance):
    return min(0.02, distance / 4)


def forward_complete(remaining, target, heading_error):
    """A forward primitive must also keep its initial heading."""
    return remaining <= forward_tolerance(target) and abs(heading_error) <= math.radians(1.5)


def motion_gate(start, finish, distance, angle):
    """Project settled motion onto the start heading and check signed yaw."""
    dx, dy = finish[0] - start[0], finish[1] - start[1]
    c, s = math.cos(start[2]), math.sin(start[2])
    forward, lateral = dx * c + dy * s, -dx * s + dy * c
    yaw = math.remainder(finish[2] - start[2], math.tau)
    distance_ok = not distance or abs(forward - distance) <= abs(distance) * 0.05
    yaw_ok = abs(math.remainder(yaw - angle, math.tau)) <= math.radians(3)
    return dict(
        commanded_forward_m=distance,
        commanded_yaw_deg=math.degrees(angle),
        measured_forward_m=forward,
        measured_lateral_m=lateral,
        measured_yaw_deg=math.degrees(yaw),
        passed=distance_ok and yaw_ok,
    )


class IsaacError(RuntimeError):
    """The simulator crashed or failed to shut down."""


def parse_args(argv=None):
    """Parse scene-independent scoring limits without importing ROS or Isaac."""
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
    p.add_argument(
        "--drive-smoke", action="store_true", help="check velocity pulse and primitives"
    )
    p.add_argument("--rgbd", action="store_true", help="pass timestamp-matched depth to policy")
    p.add_argument("--waypoint-pd", action="store_true", help="use RVLN waypoint controller")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument(
        "--drive-budget",
        action="store_true",
        default=True,
        help="count simulated actuation time only (default)",
    )
    budget.add_argument(
        "--episode-budget",
        dest="drive_budget",
        action="store_false",
        help="count the full simulation clock (legacy comparisons only)",
    )
    p.add_argument(
        "--goal-auto-stop", action="store_true", help="use evaluator stop for all policies"
    )
    p.add_argument("--wall-seconds", type=float, default=480, help="wall clock watchdog")
    return p.parse_args(argv)


def main():
    from PIL import Image
    from bench.navida_step import Action, angle_delta, decode_action
    from usim.bridges.ros_runtime import load_ros_python
    from usim.simulation import SimulationConfig
    from usim_isaacsim import IsaacSimulator

    args = parse_args()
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
    goal_radius = e.get("goal_radius_m", 0.3)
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
    pose_stamp = None
    rgb_count = 0
    max_pose_gap = 0.0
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
    poses.writerow(["t", "x", "y", "yaw", "wall_s"])
    commands.writerow(["t", "v", "w", "wall_s"])

    def on_pose(msg):
        nonlocal pose, pose_wall, pose_stamp, max_pose_gap, length
        sample = stamp(msg)
        if pose_stamp is not None and sample <= pose_stamp:
            return
        pose_stamp = sample
        now = time.monotonic()
        if recording and pose_wall:
            max_pose_gap = max(max_pose_gap, now - pose_wall)
        pt, q = msg.pose.position, msg.pose.orientation
        a = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        new = (pt.x, pt.y, a)
        if recording and pose is not None:
            length += math.dist(pose[:2], new[:2])
            poses.writerow([sample[0] + sample[1] * 1e-9 - t0, *new, now - wall_start])
        pose = new
        pose_wall = now

    def on_rgb(msg):
        nonlocal rgb, rgb_wall, rgb_count
        if recording:
            rgb_count += 1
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
    last_active = False
    motor_armed = False

    def tick(v=0.0, w=0.0):
        nonlocal last_cmd, last_active
        rclpy.spin_once(node, timeout_sec=0.025)
        now = time.monotonic()
        if errors or not thread.is_alive():
            raise IsaacError(f"Isaac exited: {errors}")
        if now - pose_wall >= 0.5:
            v = w = 0.0
        active = bool(v or w)
        if command_due(motor_armed, active, last_active, now - last_cmd):
            msg = Twist()
            msg.linear.x, msg.angular.z = v, w
            pub.publish(msg)
            last_cmd, last_active = now, active
            if recording:
                commands.writerow([clock - t0, msg.linear.x, msg.angular.z, now - wall_start])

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
    drive_elapsed = 0.0
    wall_start = None
    diagnostic = None
    gate_results = {}

    def budget(drive_total):
        if time.monotonic() >= wall_limit:
            if args.drive_budget:
                raise TimeoutError("Episode wall watchdog expired")
            return "wall_time_limit"
        return motion_end(
            clock - t0,
            drive_total if args.drive_budget else None,
            time.monotonic() - pose_wall,
            args.max_sim_seconds,
        )

    def at_goal():
        return in_goal(pose, e["goal_xy"], goal_radius)

    def run_primitive(action, i, *, scored):
        nonlocal drive_elapsed, diagnostic
        drive_start = clock
        limit = None
        px, py, pyaw = pose
        primitive_start_wall = time.monotonic()
        deadline = drive_start + 25
        wall_deadline = primitive_start_wall + 60
        while True:
            now = time.monotonic()
            remaining = action.distance - (
                (pose[0] - px) * math.cos(pyaw) + (pose[1] - py) * math.sin(pyaw)
            )
            angle = angle_delta(pyaw + action.angle, pose[2])
            if action.distance and forward_complete(remaining, action.distance, angle):
                break
            if action.angle and primitive_turn_complete(
                angle,
                action.angle,
                evaluator=scored and args.goal_auto_stop,
            ):
                break
            diagnostic = dict(
                action=i,
                remaining_m=remaining if action.distance else None,
                remaining_rad=angle,
                pose_age_s=now - pose_wall,
                primitive_sim_s=clock - drive_start,
                primitive_wall_s=now - primitive_start_wall,
                episode_sim_s=clock - t0,
            )
            limit = budget(drive_elapsed + clock - drive_start) if scored else None
            if scored and (limit or (args.goal_auto_stop and at_goal())):
                break
            if clock >= deadline:
                raise TimeoutError(f"Primitive simulated motion deadline: {diagnostic}")
            if now >= wall_deadline:
                raise TimeoutError(f"Primitive wall watchdog expired: {diagnostic}")
            v = (
                min(0.1, max(0.04, remaining))
                if action.distance and remaining > forward_tolerance(action.distance)
                else 0.0
            )
            w = max(-0.35, min(0.35, 2 * angle))
            tick(v, w)
        drive_elapsed += clock - drive_start
        settle = clock + 0.3
        wait(lambda: clock >= settle, 10, "post-actuation settling")
        return limit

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
            motor_armed = True
            print("SIM_MOTOR_ENABLED", enabled.result().message, flush=True)
            start = pose
            t0 = clock
            recording = True
            wall_start = time.monotonic()
            wall_limit = wall_start + args.wall_seconds
            poses.writerow([0, *pose, 0])
            if args.drive_smoke:
                until = clock + 5
                watchdog = time.monotonic() + 30
                while clock < until:
                    if time.monotonic() >= watchdog or time.monotonic() - pose_wall > 2:
                        raise TimeoutError("Model-free drive watchdog expired")
                    tick(0.2)
                settle = clock + 0.3
                wait(lambda: clock >= settle, 10, "post-pulse settling")
                gate_results["straight_pulse"] = motion_gate(start, pose, 1.0, 0.0)
                for label, distance, angle in (
                    ("straight_primitive", 1.0, 0.0),
                    ("left_primitive", 0.0, math.pi / 2),
                    ("right_primitive", 0.0, -math.pi / 2),
                ):
                    gate_start = pose
                    run_primitive(Action(distance, angle), label, scored=False)
                    gate_results[label] = motion_gate(gate_start, pose, distance, angle)
                print("MOTION_GATE", json.dumps(gate_results), flush=True)
                if not all(row["passed"] for row in gate_results.values()):
                    raise RuntimeError("Model-free motion gate did not meet distance/yaw limits")
                reason = "drive_smoke"
            for i in range(0 if args.drive_smoke else args.max_actions):
                limit = budget(drive_elapsed)
                if limit:
                    reason = limit
                    break
                if args.goal_auto_stop and i and at_goal():
                    reason = "goal_radius"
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
                limit = budget(drive_elapsed)
                if limit:
                    reason = limit
                    break
                drive_start = clock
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
                        limit = (
                            budget(drive_elapsed + clock - drive_start)
                            if args.drive_budget
                            else None
                        )
                        if limit or (args.goal_auto_stop and at_goal()):
                            break
                        if time.monotonic() > drive_deadline:
                            raise TimeoutError("Waypoint wall watchdog expired")
                        tick(cmd.linear, cmd.angular)
                    drive_elapsed += clock - drive_start
                    # Waypoint policies have no stop token.
                    if at_goal():
                        reason = "goal_radius"
                        break
                    if limit:
                        reason = limit
                        break
                    continue
                action = decode_action(ret["embedding"][0])
                if not action.distance and not action.angle:
                    reason = "model_stop"
                    break
                limit = run_primitive(action, i, scored=True)
                if args.goal_auto_stop and at_goal():
                    reason = "goal_radius"
                    break
                if limit:
                    reason = limit
                    break
            settle = clock + 0.3
            wait(lambda: clock >= settle, 10, "final settling")
    except Exception as exc:
        reason = "isaac_error" if isinstance(exc, IsaacError) else "harness_error"
        error = repr(exc)
        print(error, flush=True)
    finally:
        wall_end = time.monotonic()
        recording = False
        pub.publish(Twist())
        stop.set()
        thread.join(timeout=30)
        if errors or thread.is_alive():
            reason = "isaac_error"
        if not args.capture_goal or not capture_done or reason == "isaac_error":
            d = math.dist(pose[:2], e["goal_xy"]) if pose is not None and start else None
            valid = reason not in {"isaac_error", "harness_error"}
            success = valid and d is not None and d <= goal_radius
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
                "timeout": reason in {"sim_time_limit", "wall_time_limit"},
                "valid_run": valid,
                "isaac_errors": errors,
                "isaac_thread_alive": thread.is_alive(),
                "budget": {
                    "sim_time_basis": "drive" if args.drive_budget else "episode",
                    "sim_seconds": args.max_sim_seconds,
                    "max_actions": args.max_actions,
                    "wall_seconds": args.wall_seconds,
                },
                "episode_sim_s": clock - t0 if start else None,
                "drive_sim_s": drive_elapsed if start else None,
                "episode_wall_s": wall_end - wall_start if start else None,
                "rgb_callbacks": rgb_count,
                "max_pose_wall_gap_s": max_pose_gap,
                "last_primitive": diagnostic,
                "motion_gate": gate_results,
                "error": error,
                "start_xyyaw": start,
                "final_xyyaw": pose if start else None,
            }
            (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        pose_file.close()
        cmd_file.close()
        node.destroy_node()
        rclpy.shutdown()
    if error or errors or thread.is_alive():
        raise RuntimeError(f"run error={error}, Isaac errors={errors}, alive={thread.is_alive()}")


if __name__ == "__main__":
    main()
