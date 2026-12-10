"""Run an RVLN policy in a separate GPU allocation using a shared-file mailbox."""
import argparse
import json
from pathlib import Path
import time
import traceback

from PIL import Image
import numpy as np
import torch
from bench.replay import build_backend


def put(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mailbox', type=Path)
    p.add_argument('backend')
    p.add_argument('checkpoint')
    args = p.parse_args()
    policy = build_backend(args.backend, args.checkpoint, 'cuda:0', 120000)
    print('ready', torch.cuda.get_device_name(0), policy.model_info(), flush=True)
    put(args.mailbox / 'ready.json', {'backend': args.backend})
    previous = None
    episode = None
    while True:
        for request in sorted(args.mailbox.glob('*/request-*.json')):
            response = request.with_name(request.name.replace('request-', 'response-'))
            if response.exists():
                continue
            try:
                data = json.loads(request.read_text())
                if episode != request.parent:
                    previous = None
                    episode = request.parent
                    torch.manual_seed(data['seed'])
                    if hasattr(policy, 'reset'):
                        policy.reset()
                with Image.open(request.with_suffix('.png')) as image:
                    current = image.convert('RGB')
                if args.backend == 'movla':
                    policy.set_motion_state(data['pose_xyyaw'], data['velocity_vw'])
                goal = None
                if data.get('goal_image'):
                    with Image.open(request.parent / data['goal_image']) as image:
                        goal = image.convert('RGB')
                start = time.monotonic()
                output, diag = policy.infer(
                    current_image=current, past_image=previous or current,
                    lang_instruction=data.get('instruction'), goal_image=goal,
                    goal_pose_xy_theta=None,
                )
                torch.cuda.synchronize()
                result = {
                    'embedding': np.asarray(output).tolist(),
                    'inference_ms': float(diag['inference_ms']),
                    'wall_ms': (time.monotonic() - start) * 1000,
                    'raw_response': diag.get('raw_response'),
                }
                previous = current
                put(response, result)
                print(request, result, flush=True)
            except Exception as exc:
                traceback.print_exc()
                put(response, {'error': f'{type(exc).__name__}: {exc}'})
        time.sleep(0.05)


if __name__ == '__main__':
    main()
