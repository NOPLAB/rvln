"""Check NaVILA load options without CUDA or checkpoint dependencies."""


def test_navila_keeps_accelerate_placement(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rvln_remote.backends.navila import NaVILABackend

    class DispatchedModel:
        config = SimpleNamespace(num_video_frames=8)

        def to(self, *_args, **_kwargs):
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")

        def eval(self):
            return self

    model = DispatchedModel()
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=123)),
    )

    def load(*args, **kwargs):
        assert args == ("checkpoint", "checkpoint")
        assert kwargs == {
            "max_memory": {1: 29 * 1024**3, "cpu": 123},
            "attn_implementation": "eager",
        }
        return None, model, None, 2048

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                device=lambda _: nullcontext(),
                current_device=lambda: 1,
                mem_get_info=lambda: (32 * 1024**3, 32 * 1024**3),
                is_available=lambda: True,
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "llava.conversation",
        SimpleNamespace(
            SeparatorStyle=None,
            conv_templates=None,
        ),
    )
    monkeypatch.setitem(sys.modules, "llava.constants", SimpleNamespace(IMAGE_TOKEN_INDEX=-200))
    monkeypatch.setitem(
        sys.modules,
        "llava.mm_utils",
        SimpleNamespace(
            KeywordsStoppingCriteria=None,
            process_images=None,
            tokenizer_image_token=None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "llava.model.builder",
        SimpleNamespace(
            load_pretrained_model=load,
        ),
    )
    backend = NaVILABackend(checkpoint_dir="checkpoint", device="cuda:1")
    assert backend._model is model
