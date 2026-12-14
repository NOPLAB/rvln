"""NaVILA single-GPU checkpoint and same-instruction episode smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from importlib.metadata import distribution
from pathlib import Path

_CHECKPOINT_REV = "b2294e96581454468d6b94f38201f4f965ef48b7"
_TRANSFORMERS_URL = "https://github.com/moojink/transformers-openvla-oft.git"
_TRANSFORMERS_REV = "bc339d9ad707454c0c115970db43c260067c61ab"
_COMPONENTS = ("llm", "mm_projector", "vision_tower")
_REQUIRED = {
    "config.json",
    "llm/config.json",
    "llm/generation_config.json",
    "llm/model.safetensors.index.json",
    "llm/special_tokens_map.json",
    "llm/tokenizer.json",
    "llm/tokenizer_config.json",
    "mm_projector/config.json",
    "mm_projector/model.safetensors",
    "vision_tower/config.json",
    "vision_tower/model.safetensors",
    "vision_tower/preprocessor_config.json",
} | {f"llm/model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
_IMAGES = ("robot_source.jpg", "50_orig.jpg", "K2-1.png", "K2-2.png", "K2-3.png")
_INSTRUCTION = "Go down the hallway and stop at the end of the hallway."


def verify_checkpoint(checkpoint: Path) -> int:
    """Check local-dir HF revision metadata for the files that upstream can load."""
    metadata = checkpoint / ".cache/huggingface/download"
    files = _REQUIRED | {
        str(path.relative_to(checkpoint))
        for directory in _COMPONENTS
        for path in (checkpoint / directory).rglob("*")
        if path.is_file()
    }
    for name in sorted(files):
        if not (checkpoint / name).is_file():
            raise ValueError(f"NaVILA checkpoint is missing {name}")
        try:
            with (metadata / f"{name}.metadata").open() as stream:
                revision = stream.readline().strip()
        except FileNotFoundError as exc:
            raise ValueError(f"No Hugging Face download metadata for {name}") from exc
        if revision != _CHECKPOINT_REV:
            raise ValueError(
                f"NaVILA {name}: expected revision {_CHECKPOINT_REV}, got {revision!r}"
            )
    return len(files)


def log(event: str, **fields) -> None:
    """Emit machine-readable validation evidence."""
    print(json.dumps({"event": event, **fields}), flush=True)


def main() -> None:
    """Verify provenance, then check that reset preserves the loaded GPU model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("--check-checkpoint", action="store_true", help="only check HF metadata")
    args = parser.parse_args()
    log("checkpoint", revision=_CHECKPOINT_REV, files=verify_checkpoint(args.checkpoint))
    if args.check_checkpoint:
        return
    if args.inputs is None:
        parser.error("inputs are required for GPU validation")

    import setuptools  # noqa: F401 - distutils shim for legacy DeepSpeed
    import torch
    import transformers
    from PIL import Image
    from rvln_remote.backends.navila import NaVILABackend

    dist = distribution("transformers")
    provenance = json.loads(dist.read_text("direct_url.json") or "{}")
    assert Path(transformers.__file__).resolve() == dist.locate_file("transformers/__init__.py")
    assert provenance.get("url") == _TRANSFORMERS_URL
    assert provenance.get("vcs_info", {}).get("commit_id") == _TRANSFORMERS_REV
    log("transformers", version=transformers.__version__, **provenance)

    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(0)
    assert "RTX PRO 6000" not in properties.name
    torch.cuda.reset_peak_memory_stats()

    def memory():
        return dict(
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )

    start = time.monotonic()
    backend = NaVILABackend(checkpoint_dir=str(args.checkpoint.resolve()), device="cuda:0")
    torch.cuda.synchronize()
    model = backend._model
    llm = model.get_llm()
    device_map = dict(llm.hf_device_map)
    embedding_device = llm.get_input_embeddings().weight.device
    vision_device = next(model.get_vision_tower().parameters()).device
    assert embedding_device == vision_device == torch.device("cuda:0")
    assert llm.config._attn_implementation == "eager"
    log(
        "load",
        ms=(time.monotonic() - start) * 1000,
        gpu=properties.name,
        capacity_bytes=properties.total_memory,
        torch=torch.__version__,
        dtype=str(model.dtype),
        frames=backend._num_frames,
        attn=llm.config._attn_implementation,
        embedding_device=str(embedding_device),
        vision_device=str(vision_device),
        device_map=device_map,
        **memory(),
    )

    def sample(name, phase):
        path = args.inputs / name
        with Image.open(path) as source:
            image = source.convert("RGB")
        start = time.monotonic()
        embedding, metrics = backend.infer(
            current_image=image,
            lang_instruction=_INSTRUCTION,
            goal_image=None,
            goal_pose_xy_theta=None,
        )
        torch.cuda.synchronize()
        assert len(backend._frames) == 1
        log(
            "sample",
            phase=phase,
            image=name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            embedding=embedding[0].tolist(),
            wall_ms=(time.monotonic() - start) * 1000,
            **metrics,
            **memory(),
        )

    for name in _IMAGES:
        backend.reset()
        sample(name, "single_image")
    assert backend._instruction == _INSTRUCTION and len(backend._frames) == 1
    before = memory()
    backend.reset()
    after = memory()
    assert not backend._frames and backend._instruction is None
    assert before == after and backend._model is model
    log("reset", same_model=True, frames=len(backend._frames), before=before, after=after)
    sample(_IMAGES[-1], "same_instruction_next_episode")
    assert backend._model is model and model.get_llm() is llm
    assert llm.hf_device_map == device_map
    assert llm.get_input_embeddings().weight.device == embedding_device
    assert next(model.get_vision_tower().parameters()).device == vision_device
    log("done", samples=len(_IMAGES) + 1, same_placement=True, **memory())


if __name__ == "__main__":
    main()
