"""The demo picks CUDA on an NVIDIA machine, MPS on Apple Silicon and the CPU otherwise."""

from types import SimpleNamespace

from agent_sanitizer.demo.local_model import pick_device


def _torch(cuda=False, bf16=True, mps=False, mps_bf16=True):
    class Tensor:
        def __mul__(self, _other):
            return self

        def sum(self):
            return self

        def item(self):
            return 4.0

    def make_ones(*_args, **_kwargs):
        if not mps_bf16:
            raise TypeError("bfloat16 is not supported on MPS")
        return Tensor()

    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, is_bf16_supported=lambda: bf16),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        ones=make_ones,
    )


def test_nvidia_gpu_comes_first():
    assert pick_device(_torch(cuda=True, mps=True)) == ("cuda", "bf16")
    assert pick_device(_torch(cuda=True, bf16=False)) == ("cuda", "fp16")


def test_apple_silicon_uses_mps():
    assert pick_device(_torch(mps=True)) == ("mps", "bf16")
    assert pick_device(_torch(mps=True, mps_bf16=False)) == ("mps", "fp16")


def test_cpu_fallback():
    assert pick_device(_torch()) == ("cpu", "fp32")
    no_mps = _torch()
    no_mps.backends = SimpleNamespace()
    assert pick_device(no_mps) == ("cpu", "fp32")
