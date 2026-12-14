"""Run an RVLN policy in a separate GPU allocation using a shared-file mailbox."""

import argparse
import json
import math
from pathlib import Path
import re
import time
import traceback

from PIL import Image
import numpy as np
import torch
from bench.replay import build_backend


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


class CmaPolicy:
    def __init__(self, checkpoint, vocab):
        from isaac_r2r.cma_model import load_model

        words = json.loads(vocab.read_text())["itos"]
        if len(words) != 2504 or words[:2] != ["<pad>", "<unk>"]:
            raise ValueError("Unexpected CMA vocabulary")
        self.words = {word: i for i, word in enumerate(words)}
        self.model = load_model(Path(checkpoint))
        self.reset()

    def reset(self):
        self.state = None
        self.previous = None

    def infer(self, current, depth_path, instruction):
        tokens = [self.words.get(w, 1) for w in re.findall(r"\w+|[^\w\s]", instruction.lower())][
            :200
        ]
        image = np.asarray(current.resize((224, 224), Image.Resampling.BILINEAR))
        with depth_path.open("rb") as stream:
            raw = np.frombuffer(stream.read(), dtype="<f4").reshape(480, 640)
        depth = np.asarray(Image.fromarray(raw).resize((256, 256), Image.Resampling.NEAREST))
        depth = np.clip(np.nan_to_num(depth, nan=0.0, posinf=10.0, neginf=0.0), 0, 10) / 10
        start = time.monotonic()
        action, self.state = self.model.act(
            image, depth[:, :, None], tokens, self.previous, self.state
        )
        self.previous = action
        distance = 0.25 if action == 1 else 0.0
        angle = {2: math.pi / 12, 3: -math.pi / 12}.get(action, 0.0)
        return [[distance, 0.0, math.cos(angle), math.sin(angle)]], {
            "inference_ms": (time.monotonic() - start) * 1000,
            "raw_response": ("stop", "forward", "left", "right")[action],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mailbox", type=Path)
    p.add_argument("backend")
    p.add_argument("checkpoint")
    p.add_argument("--cma-vocab", type=Path)
    args = p.parse_args()
    if args.backend == "cma":
        if args.cma_vocab is None:
            p.error("CMA requires --cma-vocab")
        policy = CmaPolicy(args.checkpoint, args.cma_vocab)
    else:
        policy = build_backend(args.backend, args.checkpoint, "cuda:0", 120000)
    print("ready", torch.cuda.get_device_name(0), args.backend, args.checkpoint, flush=True)
    put(args.mailbox / "ready.json", {"backend": args.backend})
    previous = None
    episode = None
    while True:
        for request in sorted(args.mailbox.glob("*/request-*.json")):
            response = request.with_name(request.name.replace("request-", "response-"))
            if response.exists():
                continue
            try:
                data = json.loads(request.read_text())
                if episode != request.parent:
                    previous = None
                    torch.manual_seed(data["seed"])
                    if hasattr(policy, "reset"):
                        policy.reset()
                    elif episode is not None:
                        # Existing production backends may keep private temporal state.
                        del policy
                        try:
                            policy = build_backend(args.backend, args.checkpoint, "cuda:0", 120000)
                        except Exception as exc:
                            raise SystemExit(f"Failed to reset {args.backend}: {exc}") from exc
                    episode = request.parent
                with Image.open(request.with_suffix(".png")) as image:
                    current = image.convert("RGB")
                if args.backend == "movla":
                    policy.set_motion_state(data["pose_xyyaw"], data["velocity_vw"])
                goal = None
                if data.get("goal_image"):
                    with Image.open(request.parent / data["goal_image"]) as image:
                        goal = image.convert("RGB")
                start = time.monotonic()
                if args.backend == "cma":
                    output, diag = policy.infer(
                        current,
                        request.with_suffix(".depth"),
                        data["instruction"],
                    )
                else:
                    output, diag = policy.infer(
                        current_image=current,
                        past_image=previous or current,
                        lang_instruction=data.get("instruction"),
                        goal_image=goal,
                        goal_pose_xy_theta=None,
                    )
                torch.cuda.synchronize()
                result = {
                    "embedding": np.asarray(output).tolist(),
                    "inference_ms": float(diag["inference_ms"]),
                    "wall_ms": (time.monotonic() - start) * 1000,
                    "raw_response": diag.get("raw_response"),
                }
                previous = current
                put(response, result)
                print(request, result, flush=True)
            except Exception as exc:
                traceback.print_exc()
                put(response, {"error": f"{type(exc).__name__}: {exc}"})
        time.sleep(0.05)


if __name__ == "__main__":
    main()
