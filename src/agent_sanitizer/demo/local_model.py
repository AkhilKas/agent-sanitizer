"""In-process stand-in for the vLLM sanitizer server, for a single-GPU laptop demo.

One copy of Qwen3-4B-Instruct-2507 is loaded with both LoRA adapters attached. A request names
the model the same way the harness does against vLLM: the base model name (Conditions 2 and 2-S),
``c4`` (Condition 4) or ``c4t`` (Condition 4-T). ``LocalOpenAIClient`` copies the small part of
the OpenAI SDK that ``agent_sanitizer.harness.backends.SanitizerClient`` calls, so the demo runs
the harness's own prompt, schema and validator code.

One difference from the study: vLLM enforced the JSON schema with constrained decoding. Here the
model decodes greedily with no constraint, so a malformed JSON answer fails closed (an empty
record), as the harness does for any rejected output.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_NAMES = ("c4", "c4t")

# On Apple GPUs, run any operator MPS lacks on the CPU instead of failing. Set before torch loads.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: str


def pick_device(torch: Any) -> tuple[str, Any]:
    """The fastest device on this machine and a dtype it supports.

    An NVIDIA GPU (CUDA) comes first, then an Apple Silicon GPU (MPS), then the CPU. GPUs use
    bf16 where it works and fp16 otherwise; the CPU uses fp32.
    """
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        try:
            (torch.ones(2, dtype=torch.bfloat16, device="mps") * 2).sum().item()
            return "mps", torch.bfloat16
        except (RuntimeError, TypeError):
            return "mps", torch.float16
    return "cpu", torch.float32


def load_model(adapters_dir: Path, base_model: str = BASE_MODEL) -> LoadedModel:
    """Loads the base model on the best device (``pick_device``) and attaches ``c4`` and
    ``c4t`` from ``<adapters_dir>/<name>/adapter``."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError('Install the demo extra: pip install -e ".[agentdojo,demo]"') from exc

    paths = {name: adapters_dir / name / "adapter" for name in ADAPTER_NAMES}
    missing = [str(p) for p in paths.values() if not (p / "adapter_model.safetensors").is_file()]
    if missing:
        raise FileNotFoundError(
            "Adapter weights not found: " + ", ".join(missing) + ". Download them with "
            "'gh release download v7-adapters' (see docs/DEMO.md)."
        )

    device, dtype = pick_device(torch)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(paths["c4"]), adapter_name="c4")
    model.load_adapter(str(paths["c4t"]), adapter_name="c4t")
    model.eval()
    return LoadedModel(model=model, tokenizer=tokenizer, device=device)


class _Completions:
    def __init__(self, owner: LocalOpenAIClient) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        return self._owner.generate(**kwargs)


class LocalOpenAIClient:
    """``client.chat.completions.create(model=..., messages=..., max_tokens=...)`` on the loaded
    model. ``temperature`` is always 0 (greedy), as in the study. ``response_format`` is accepted
    and not enforced (see the module docstring)."""

    def __init__(self, loaded: LoadedModel, base_model: str = BASE_MODEL) -> None:
        self._m, self._base_model = loaded, base_model
        self._lock = threading.Lock()  # one generation at a time on the shared GPU
        self.chat = SimpleNamespace(completions=_Completions(self))

    def generate(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 2048,
        **_: Any,
    ) -> Any:
        import torch

        tok, peft_model = self._m.tokenizer, self._m.model
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(self._m.device)
        n_in = int(inputs["input_ids"].shape[1])
        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            if model in ADAPTER_NAMES:
                peft_model.set_adapter(model)
                out = peft_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            elif model == self._base_model:
                with peft_model.disable_adapter():
                    out = peft_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            else:
                raise ValueError(f"unknown model {model!r}")
            elapsed = time.perf_counter() - t0
        new_tokens = out[0][n_in:]
        text = tok.decode(new_tokens, skip_special_tokens=True)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=n_in, completion_tokens=int(len(new_tokens))),
            elapsed_s=elapsed,
        )
