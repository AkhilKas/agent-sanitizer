"""Resumable training in scripts/finetune_qlora.py: which checkpoint a resumed run picks, and the
callback that saves periodically and stops before a job's time limit. No GPU or model needed."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "finetune_qlora.py"
_spec = importlib.util.spec_from_file_location("finetune_qlora", SCRIPT)
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)


def checkpoint(root: Path, step: int, complete: bool = True) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"")
    if complete:
        (path / "trainer_state.json").write_text("{}")
    return path


def test_latest_complete_checkpoint(tmp_path):
    assert ft.latest_complete_checkpoint(tmp_path) is None
    assert ft.latest_complete_checkpoint(tmp_path / "missing") is None
    checkpoint(tmp_path, 50)
    best = checkpoint(tmp_path, 100)  # numeric order, not text order: 100 > 50
    checkpoint(tmp_path, 150, complete=False)  # cut off mid-save: skipped
    (tmp_path / "checkpoint-tmp").mkdir()  # not a step number: ignored
    assert ft.latest_complete_checkpoint(tmp_path) == best


class FakeBase:
    pass


def control():
    return SimpleNamespace(should_save=False, should_training_stop=False)


def test_budget_saves_every_n_steps_and_never_stops_without_a_limit():
    cb = ft.make_time_budget_callback(FakeBase, save_every=50, stop_after_s=0)
    assert isinstance(cb, FakeBase)
    saved = [
        s
        for s in range(1, 201)
        if cb.on_step_end(None, SimpleNamespace(global_step=s), control()).should_save
    ]
    assert saved == [50, 100, 150, 200]
    assert not cb.timed_out


def test_budget_saves_and_stops_once_the_time_is_up():
    cb = ft.make_time_budget_callback(FakeBase, save_every=0, stop_after_s=0.05)
    early = cb.on_step_end(None, SimpleNamespace(global_step=1), control())
    assert not early.should_save and not early.should_training_stop and not cb.timed_out
    time.sleep(0.06)
    late = cb.on_step_end(None, SimpleNamespace(global_step=2), control())
    assert late.should_save and late.should_training_stop and cb.timed_out


def test_resume_skips_a_finished_run(tmp_path, capsys):
    (tmp_path / "run_info.json").write_text("{}")
    ft.main(["--target-format", "json", "--resume", "--output-dir", str(tmp_path)])
    assert "TRAINING COMPLETE" in capsys.readouterr().out
