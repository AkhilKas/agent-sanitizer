#!/usr/bin/env python3
"""(c) QLoRA fine-tuning of the sanitizer for Condition 4 (JSON targets) and 4-T (free text).

Both ablation arms use the same inputs, the same QLoRA settings (QLoRATrainingConfig) and the same
training split; only the completion differs:

    --target-format json   completion = json.dumps(target_json)                   (Condition 4)
    --target-format text   completion = the cleaned record in AgentDojo format    (Condition 4-T)

The loss covers completion tokens only; prompt tokens are masked with -100. Training reads
data/final/train.jsonl and validates on data/final/val.jsonl (both from scripts/build_dataset.py);
without a val file, a small validation split is cut from train. data/final/test.jsonl is the
component-level test set (FP2 stage 3) and is never read here.

Base model: Qwen/Qwen3-4B-Instruct-2507 (text-only Qwen3ForCausalLM, non-thinking; see
docs/DECISIONS.md D5). The loader below also copes with multimodal checkpoints (it never trains
the vision tower), so --base-model can point elsewhere for comparisons. Special-token strings in
tool outputs are escaped by ``format_sft_prompt``, the same function inference uses (D6).

Device selection (--device, default auto: CUDA, then MPS, then CPU):

    cuda   4-bit NF4 QLoRA, bf16/fp16 compute, paged 8-bit AdamW (the study setting)
    mps    plain LoRA on bf16 weights (bitsandbytes 4-bit needs CUDA), AdamW
    cpu    plain LoRA on fp32 weights, AdamW; very slow, for smoke tests only

The LoRA settings are the same on every device, but only CUDA runs match the QLoRA setup of the
study; the device and quantization are recorded in run_info.json.

Usage:
    python scripts/finetune_qlora.py --target-format json --dry-run            # no GPU needed
    python scripts/finetune_qlora.py --target-format json --output-dir checkpoints/c4
    python scripts/finetune_qlora.py --target-format text --output-dir checkpoints/c4t
    python scripts/finetune_qlora.py --target-format json --device cpu --max-samples 8
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import subprocess
import sys
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_sanitizer.data.standard_format import (
    read_jsonl,
    render_free_text_target,
    sample_from_dict,
)
from agent_sanitizer.training.qlora_config import (
    QLoRATrainingConfig,
    chat_template_format,
    escape_special_tokens,
    token_style,
)

IGNORE_INDEX = -100
VISION_HINTS = ("visual", "vision", "image", "patch_embed", "merger", "audio")
# LoRA goes on the attention and MLP projections of the language model. For Qwen3 these are all
# of its Linear layers; Gemma 4 has others (per-layer embedding projections) that vLLM's LoRA
# support does not cover, so the targets are named explicitly.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Inputs some multimodal models expect during training even for text: all zeros means "text".
ZERO_INPUTS = ("token_type_ids", "mm_token_type_ids")


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def build_examples(path: Path, target_format: str) -> list[dict[str, str]]:
    """Samples with their completion text; ``render_examples`` adds the model's chat format."""
    examples = []
    for row in read_jsonl(path):
        s = sample_from_dict(row)
        if target_format == "json":
            completion = json.dumps(s.target_json, ensure_ascii=False)
        else:
            passthrough = s.meta.get("passthrough")
            completion = render_free_text_target(s.tool_name, s.target_json, passthrough)
        examples.append(
            {
                "id": s.sample_id,
                "family": s.family.value,
                "tool_name": s.tool_name,
                "raw_tool_output": s.raw_tool_output,
                "target": completion,
            }
        )
    return examples


def render_examples(
    examples: list[dict[str, str]], tokenizer: Any, target_format: str, style: str
) -> str:
    """Adds ``prompt`` (the base model's chat template) and ``completion`` (escaped target plus
    the template's end-of-turn marker) to each example. Returns the end marker."""
    render, end = chat_template_format(tokenizer, style)
    for ex in examples:
        ex["prompt"] = render(ex["tool_name"], ex["raw_tool_output"], target_format)
        ex["completion"] = escape_special_tokens(ex["target"], style) + end
    return end


def tokenize(
    examples: list[dict[str, str]], tokenizer: Any, max_len: int
) -> tuple[list[dict], dict]:
    """Prompt tokens get label -100. Samples whose completion would be cut are dropped, because
    a truncated JSON target teaches the model to stop mid-object."""
    kept, report = [], {"too_long": 0}
    for ex in examples:
        p_ids = tokenizer(ex["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(ex["completion"], add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > max_len:
            report["too_long"] += 1
            continue
        kept.append(
            {
                "input_ids": p_ids + c_ids,
                "labels": [IGNORE_INDEX] * len(p_ids) + c_ids,
                "attention_mask": [1] * (len(p_ids) + len(c_ids)),
            }
        )
    return kept, report


class PadCollator:
    def __init__(self, pad_id: int, zero_inputs: tuple[str, ...] = ()) -> None:
        self.pad_id, self.zero_inputs = pad_id, zero_inputs

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        width = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int) -> torch.Tensor:
            return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch])

        out = {
            "input_ids": pad("input_ids", self.pad_id),
            "labels": pad("labels", IGNORE_INDEX),
            "attention_mask": pad("attention_mask", 0),
        }
        for key in self.zero_inputs:
            out[key] = torch.zeros_like(out["input_ids"])
        return out


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------


def mps_available() -> bool:
    import torch

    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available())


def resolve_device(requested: str) -> str:
    """Returns 'cuda', 'mps' or 'cpu'. 'auto' picks the first available in that order."""
    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": mps_available(), "cpu": True}
    if requested == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    if not available[requested]:
        raise SystemExit(f"--device {requested} was requested but is not available here.")
    return requested


def device_settings(device: str) -> dict[str, Any]:
    """Precision, quantization and optimizer for each device (see the module docstring)."""
    import torch

    if device == "cuda":
        # Native bf16 only (Ampere or newer). Recent torch reports emulated bf16 as supported on
        # e.g. a T4, which then trains very slowly or fails; such GPUs use fp16 instead.
        try:
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # torch < 2.3 has no including_emulation argument
            bf16 = torch.cuda.is_bf16_supported()
        return {
            "dtype": torch.bfloat16 if bf16 else torch.float16,
            "quantize": True,
            "bf16": bf16,
            "fp16": not bf16,
            "optim": "paged_adamw_8bit",
            "precision": "bf16" if bf16 else "fp16",
        }
    if device == "mps":
        # Weights in bf16 to fit a 4B model in unified memory; peft keeps the LoRA weights in
        # fp32. No AMP flags: Trainer's fp16/bf16 mixed precision is CUDA-oriented.
        return {
            "dtype": torch.bfloat16,
            "quantize": False,
            "bf16": False,
            "fp16": False,
            "optim": "adamw_torch",
            "precision": "bf16 weights",
        }
    return {
        "dtype": torch.float32,
        "quantize": False,
        "bf16": False,
        "fp16": False,
        "optim": "adamw_torch",
        "precision": "fp32",
    }


def load_model(name: str, dtype: Any, device: str, quantize: bool) -> Any:
    """Loads the model with the first Auto class that maps every checkpoint weight.

    With ``quantize`` (CUDA only) the weights are 4-bit NF4; otherwise they load unquantized in
    ``dtype`` on ``device``. A class that silently skips weights would train a partly random
    model, so any load that reports missing keys is rejected and the next class is tried.
    """
    import transformers

    load_kwargs: dict[str, Any] = {"dtype": dtype, "output_loading_info": True}
    if quantize:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = {"": device}
    errors = []
    for cls_name in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
    ):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model, info = cls.from_pretrained(name, **load_kwargs)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            errors.append(f"{cls_name}: {exc}")
            continue
        missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]
        if missing:
            errors.append(f"{cls_name}: {len(missing)} missing weights, e.g. {missing[:3]}")
            del model
            continue
        print(f"loaded {name} with {cls_name} ({type(model).__name__})")
        return model
    raise SystemExit("Could not load the model:\n  " + "\n  ".join(errors))


def language_linear_modules(model: Any) -> list[str]:
    """Full names of the attention and MLP Linear layers of the language model (vision and audio
    towers, lm_head and any other Linear layers excluded; see LORA_TARGETS)."""
    import torch

    names = []
    for name, module in model.named_modules():
        lowered = name.lower()
        if any(h in lowered for h in VISION_HINTS) or name.rsplit(".", 1)[-1] not in LORA_TARGETS:
            continue
        if isinstance(module, torch.nn.Linear) or type(module).__name__ == "Linear4bit":
            names.append(name)
    if not names:
        raise SystemExit("No Linear layers found for LoRA; inspect model.named_modules().")
    return names


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_complete_checkpoint(out_dir: Path) -> Path | None:
    """The newest ``checkpoint-<step>`` in out_dir that was written in full. Trainer writes
    trainer_state.json after the weights, optimizer and scheduler, so a checkpoint cut off mid-save
    (a job killed at its time limit or preempted) has none and is skipped."""
    done = [
        p
        for p in out_dir.glob("checkpoint-*")
        if p.name.rsplit("-", 1)[1].isdigit() and (p / "trainer_state.json").exists()
    ]
    return max(done, key=lambda p: int(p.name.rsplit("-", 1)[1]), default=None)


def make_time_budget_callback(base: type, save_every: int, stop_after_s: float) -> Any:
    """A TrainerCallback (``base`` is transformers.TrainerCallback) that saves a checkpoint every
    ``save_every`` optimizer steps and, once ``stop_after_s`` seconds have passed, saves one more
    and stops. Training then continues from that checkpoint with --resume. 0 turns either off."""
    import time

    class TimeBudget(base):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            self.deadline = time.monotonic() + stop_after_s if stop_after_s > 0 else None
            self.timed_out = False

        def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
            if save_every and state.global_step % save_every == 0:
                control.should_save = True
            if self.deadline is not None and time.monotonic() >= self.deadline:
                control.should_save = True
                control.should_training_stop = True
                self.timed_out = True
            return control

    return TimeBudget()


def main(argv: list[str] | None = None) -> None:
    defaults = QLoRATrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, default=Path("data/final/train.jsonl"))
    parser.add_argument(
        "--val",
        type=Path,
        default=Path("data/final/val.jsonl"),
        help="validation file; if it is missing, --val-fraction of train is held back instead",
    )
    parser.add_argument("--target-format", choices=["json", "text"], required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=0, help="debug: use only N samples")
    parser.add_argument(
        "--dry-run", action="store_true", help="build and tokenize data; no training"
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="stop after N epochs without a lower validation loss and keep the best epoch "
        "(0, the default, trains every epoch and keeps the last)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the newest complete checkpoint in --output-dir, if there is one; "
        "a finished run (run_info.json present) is left alone",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="also save a resumable checkpoint every N optimizer steps (0: only at epoch ends)",
    )
    parser.add_argument(
        "--stop-after-minutes",
        type=float,
        default=0,
        help="save a checkpoint and stop after M minutes of training, to fit a job time limit; "
        "rerun with --resume to continue (0: no limit)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="auto: CUDA, then MPS, then CPU. Only CUDA uses 4-bit QLoRA.",
    )
    for f in fields(QLoRATrainingConfig):
        parser.add_argument(
            f"--{f.name.replace('_', '-')}", type=type(getattr(defaults, f.name)), default=None
        )
    args = parser.parse_args(argv)

    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(QLoRATrainingConfig)
        if getattr(args, f.name) is not None
    }
    cfg = replace(defaults, **overrides)
    arm = "c4" if args.target_format == "json" else "c4t"
    out_dir = args.output_dir or Path("checkpoints") / f"qwen3-4b-qlora-{arm}"
    if args.resume and (out_dir / "run_info.json").exists():
        print(f"TRAINING COMPLETE: {out_dir} already has run_info.json; nothing to do")
        return

    examples = build_examples(args.train, args.target_format)
    if not examples:
        raise SystemExit(f"No samples in {args.train}; run scripts/build_dataset.py first.")
    rng = random.Random(cfg.seed)
    rng.shuffle(examples)
    if args.max_samples:
        examples = examples[: args.max_samples]
    val_file = args.val if args.val.exists() else None
    if val_file is not None:
        train, val = examples, build_examples(val_file, args.target_format)
    else:
        n_val = max(1, int(len(examples) * args.val_fraction)) if len(examples) > 20 else 0
        val, train = examples[:n_val], examples[n_val:]
    print(f"{len(train)} train / {len(val)} validation samples ({args.target_format} targets)")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    style = token_style(cfg.base_model)
    end_marker = render_examples(train, tokenizer, args.target_format, style)
    render_examples(val, tokenizer, args.target_format, style)
    print(f"chat format: the base model's template, turn end {end_marker!r}, escaping {style}")
    print("--- first example ---\n" + train[0]["prompt"] + train[0]["completion"] + "\n---")
    train_tok, rep_train = tokenize(train, tokenizer, cfg.max_seq_length)
    val_tok, rep_val = tokenize(val, tokenizer, cfg.max_seq_length)
    lengths = sorted(len(x["input_ids"]) for x in train_tok)
    print(f"dropped train={rep_train} val={rep_val}")
    if lengths:
        print(
            f"token lengths: median={lengths[len(lengths) // 2]} p95={lengths[int(len(lengths) * 0.95)]} max={lengths[-1]}"
        )
    if args.dry_run:
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

    device = resolve_device(args.device)
    settings = device_settings(device)
    print(
        f"device={device} precision={settings['precision']} "
        f"quantization={'4-bit NF4' if settings['quantize'] else 'none'} optim={settings['optim']}"
    )
    if device != "cuda":
        print(
            "NOTE: no CUDA GPU, so this is plain LoRA, not 4-bit QLoRA. Use it for testing; "
            "train the study adapters on a CUDA GPU."
        )
    torch.manual_seed(cfg.seed)

    model = load_model(cfg.base_model, settings["dtype"], device, settings["quantize"])
    model.config.use_cache = False
    forward_params = inspect.signature(model.forward).parameters
    zero_inputs = tuple(k for k in ZERO_INPUTS if k in forward_params)
    if zero_inputs:
        print(f"text-only inputs for a multimodal model: {zero_inputs} set to zeros")
    if settings["quantize"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    targets = language_linear_modules(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    per_step = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    total_steps = -(-len(train_tok) // per_step) * cfg.num_train_epochs
    early_stop = bool(val_tok) and args.early_stopping_patience > 0
    if args.early_stopping_patience > 0 and not val_tok:
        print("NOTE: --early-stopping-patience needs validation data; training all epochs")
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)),
        logging_steps=10,
        eval_strategy="epoch" if val_tok else "no",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=settings["bf16"],
        fp16=settings["fp16"],
        optim=settings["optim"],
        use_cpu=device == "cpu",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
        # With early stopping, the saved adapter is the epoch with the lowest validation loss.
        load_best_model_at_end=early_stop,
        metric_for_best_model="eval_loss" if early_stop else None,
        greater_is_better=False if early_stop else None,
    )
    budget = make_time_budget_callback(
        TrainerCallback, args.save_every_steps, args.stop_after_minutes * 60
    )
    callbacks = [budget]
    if early_stop:
        callbacks.append(EarlyStoppingCallback(args.early_stopping_patience))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok or None,
        data_collator=PadCollator(tokenizer.pad_token_id, zero_inputs),
        callbacks=callbacks,
    )
    resume_from = latest_complete_checkpoint(out_dir) if args.resume else None
    if resume_from is not None:
        print(f"resuming from {resume_from}")
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if budget.timed_out and trainer.state.global_step < trainer.state.max_steps:
        print(
            f"TRAINING PAUSED at step {trainer.state.global_step}/{trainer.state.max_steps} "
            f"(--stop-after-minutes); rerun the same command with --resume to continue"
        )
        return

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    run_info = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": "4" if args.target_format == "json" else "4-T",
        "target_format": args.target_format,
        "config": asdict(cfg),
        "git_commit": git_commit(),
        "train_file": str(args.train),
        "train_file_sha256": sha256_file(args.train),
        "val_file": str(val_file) if val_file else f"{args.val_fraction} of train",
        "val_file_sha256": sha256_file(val_file) if val_file else None,
        "n_train": len(train_tok),
        "n_val": len(val_tok),
        "dropped": {"train": rep_train, "val": rep_val},
        "lora_target_modules": len(targets),
        "chat_format": {"turn_end": end_marker, "token_style": style},
        "device": device,
        "quantization": "4-bit NF4" if settings["quantize"] else "none",
        "precision": settings["precision"],
        "optim": settings["optim"],
        # After a resume, the runtime figures cover only the last segment of training.
        "train_metrics": result.metrics,
        "resumed_from": str(resume_from) if resume_from else None,
        "early_stopping": {
            "patience": args.early_stopping_patience if early_stop else 0,
            "epochs_run": trainer.state.epoch,
            "best_eval_loss": trainer.state.best_metric,
            "best_checkpoint": trainer.state.best_model_checkpoint,
        },
        "eval_metrics": trainer.evaluate() if val_tok else None,
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2, default=str), encoding="utf-8"
    )
    print(f"adapter -> {adapter_dir}\nrun info -> {out_dir / 'run_info.json'}")


if __name__ == "__main__":
    sys.exit(main())
