"""Check NaVILA loading and episode boundaries without CUDA or model weights."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from rvln_remote.backends.navila import NaVILABackend


_GIB = 1024**3


@pytest.fixture
def runtime(monkeypatch):
    """Stand in for upstream's composite model and the nested Accelerate LLM."""
    model = Mock(config=SimpleNamespace(num_video_frames=8))
    model.get_llm.return_value = SimpleNamespace(hf_device_map={"embed": 1, "head": "cpu"})
    model.to.side_effect = NotImplementedError("Cannot copy out of meta tensor; no data!")
    model.eval.return_value = model
    tokenizer = Mock(eos_token_id=0)
    tokenizer.batch_decode.return_value = ["The next action is move forward 75 cm."]
    load = Mock(return_value=(tokenizer, model, None, 2048))
    cuda = SimpleNamespace(
        device=lambda _: nullcontext(),
        current_device=lambda: 1,
        mem_get_info=Mock(return_value=(32 * _GIB, 32 * _GIB)),
        is_available=lambda: True,
        empty_cache=Mock(),
    )
    conv = Mock(roles=("user", "assistant"), sep="<stop>", sep_style=0)
    conv.get_prompt.return_value = "prompt"
    process_images = Mock()
    modules = {
        "psutil": SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=123)),
        "torch": SimpleNamespace(cuda=cuda, float16="float16", inference_mode=nullcontext),
        "llava.conversation": SimpleNamespace(
            SeparatorStyle=SimpleNamespace(TWO=1),
            conv_templates={"llama_3": SimpleNamespace(copy=lambda: conv)},
        ),
        "llava.constants": SimpleNamespace(IMAGE_TOKEN_INDEX=-200),
        "llava.mm_utils": SimpleNamespace(
            KeywordsStoppingCriteria=Mock(),
            process_images=process_images,
            tokenizer_image_token=Mock(),
        ),
        "llava.model.builder": SimpleNamespace(load_pretrained_model=load),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(cuda=cuda, model=model, load=load, process_images=process_images)


@pytest.mark.parametrize("device_map", [{"embed": 1, "head": "cpu"}, {"": "cuda:1"}])
def test_navila_keeps_accelerate_placement(runtime, device_map):
    runtime.model.get_llm.return_value.hf_device_map = device_map
    backend = NaVILABackend(checkpoint_dir="checkpoint", device="cuda:1")
    assert backend.model_info().ready
    assert backend._model is runtime.model
    runtime.load.assert_called_once_with(
        "checkpoint",
        "checkpoint",
        max_memory={1: 29 * _GIB, "cpu": 123},
        attn_implementation="eager",
    )
    runtime.model.to.assert_not_called()


def test_navila_rejects_cpu_only_llm_at_init(runtime):
    runtime.cuda.mem_get_info.return_value = (4 * _GIB, 16 * _GIB)
    runtime.model.get_llm.return_value.hf_device_map = {"": "cpu"}
    with pytest.raises(RuntimeError, match="insufficient VRAM.*cuda:1"):
        NaVILABackend(checkpoint_dir="checkpoint", device="cuda:1")
    assert runtime.load.call_args.kwargs["max_memory"][1] == _GIB


def test_navila_releases_unused_cuda_cache_before_budgeting(runtime):
    free = 2 * _GIB

    def release_cache():
        nonlocal free
        free = 14 * _GIB

    runtime.cuda.empty_cache.side_effect = release_cache
    runtime.cuda.mem_get_info.side_effect = lambda: (free, 16 * _GIB)
    NaVILABackend(checkpoint_dir="checkpoint", device="cuda:1")
    assert runtime.load.call_args.kwargs["max_memory"][1] == 11 * _GIB


def test_navila_inference_keeps_load_time_cuda_index(runtime):
    backend = NaVILABackend(checkpoint_dir="checkpoint", device="cuda")
    runtime.cuda.current_device = lambda: 0

    def move_tensor(device, **_kwargs):
        # Bare CUDA follows the current device at transfer time.
        device = str(device)
        return f"cuda:{runtime.cuda.current_device()}" if device == "cuda" else device

    images = runtime.process_images.return_value
    images.to.side_effect = move_tensor
    tokens = sys.modules["llava.mm_utils"].tokenizer_image_token.return_value
    tokens.unsqueeze.return_value.to.side_effect = move_tensor

    backend.infer(
        current_image=Image.new("RGB", (1, 1)),
        lang_instruction="Go down the hallway.",
        goal_image=None,
        goal_pose_xy_theta=None,
    )

    generated = runtime.model.generate.call_args
    assert (generated.args[0], generated.kwargs["images"]) == ("cuda:1", "cuda:1")
    assert backend.model_info().device == "cuda:1"


def test_navila_reset_isolates_same_instruction_episodes(runtime):
    backend = NaVILABackend(checkpoint_dir="checkpoint", device="cuda:1")

    def infer(color):
        return backend.infer(
            current_image=Image.new("RGB", (1, 1), color),
            lang_instruction="Go down the hallway.",
            goal_image=None,
            goal_pose_xy_theta=None,
        )

    infer("red")
    infer("red")
    assert len(backend._frames) == 2
    backend.reset()
    assert backend._instruction is None
    result, _ = infer("blue")
    frames = runtime.process_images.call_args.args[0]
    assert [frame.getpixel((0, 0)) for frame in frames] == [(0, 0, 0)] * 7 + [(0, 0, 255)]
    assert result.tolist() == [[0.75, 0.0, 1.0, 0.0]]
    runtime.load.assert_called_once()
    assert backend._model is runtime.model
