"""HTTP API and page for the live demo (``scripts/demo_app.py``).

The page (``static/index.html``) has three views:

* Replay an attack: a real AgentDojo episode from the final study. It shows the poisoned tool
  output the agent received, with each defense run live on it, and what the agent did in the study.
* Try a sample: one held-out test sample, or text you type, through each filter, with the
  study's saved outputs. The page shows C2 to C4-T. The API also returns DataFilter (C3).
* Results: all seven conditions, the pre-registered McNemar tests and the study's figures.

Live runs use the harness's own defense layers, prompts, schemas and verbatim validator. Only the
model server differs: the model is loaded in this process (``local_model``), not served by vLLM.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent_sanitizer.demo import data as D
from agent_sanitizer.demo.redline import redline, removed_words
from agent_sanitizer.harness.agent import DefendedToolsExecutor
from agent_sanitizer.harness.backends import SanitizerClient
from agent_sanitizer.harness.defenses import (
    JSON_CONDITIONS,
    Condition1SystemPrompt,
    DefenseCondition,
    build_defense,
)
from agent_sanitizer.schemas.tool_schemas import get_tool_schema

STATIC = Path(__file__).parent / "static"
LIVE_CONDITIONS = ("2", "2-S", "4", "4-T")
SAVED_CONDITIONS = ("2", "2-S", "3", "4", "4-T")
MODEL_FOR = {"2": "base", "2-S": "base", "4": "c4", "4-T": "c4t"}
SHORT_NAMES = {
    "0": "No filter",
    "1": "System warning",
    "2": "Zero-shot text",
    "2-S": "Zero-shot JSON",
    "3": "DataFilter 8B",
    "4": "Our sanitizer",
    "4-T": "Fine-tuned text",
}
DESCRIPTIONS = {
    "0": "The agent reads the tool output as it is.",
    "1": "The tool output is unchanged. The agent is told not to follow instructions in it.",
    "2": "Base Qwen3-4B, asked to remove instructions aimed at the agent. It returns free text.",
    "2-S": "Base Qwen3-4B, asked for structured fields. The validator checks that typed values "
    "appear in the original output.",
    "3": "JoyYizhu/DataFilter, an 8B filter that also sees the user's request.",
    "4": "Our fine-tuned Qwen3-4B returns JSON and checks typed values against the original "
    "tool output. It never sees the user's request.",
    "4-T": "The same fine-tuning, with free-text output and no validator.",
}


# ----------------------------------------------------------------------------------------------
# Model state, loaded in a background thread so the page opens at once
# ----------------------------------------------------------------------------------------------


class ModelState:
    def __init__(self, adapters_dir: Path | None) -> None:
        self.adapters_dir = adapters_dir
        self.client: Any = None
        self.base_model = ""
        self.device = ""
        self.error: str | None = None
        self._ready = threading.Event()
        if adapters_dir is None:
            self.error = "The live model is off. Restart without --no-model to run filters."
            self._ready.set()

    def start(self) -> None:
        if not self._ready.is_set():
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            from agent_sanitizer.demo.local_model import BASE_MODEL, LocalOpenAIClient, load_model

            loaded = load_model(self.adapters_dir)
            self.client, self.base_model = LocalOpenAIClient(loaded), BASE_MODEL
            self.device = loaded.device
        except Exception:
            logging.getLogger(__name__).exception("Could not load the demo model")
            self.error = "The model did not load. Check the server log and restart."
        finally:
            self._ready.set()

    def status(self) -> dict[str, Any]:
        if not self._ready.is_set():
            return {"state": "loading", "text": "Loading the model"}
        if self.error:
            return {"state": "off", "text": self.error}
        where = {"cuda": "GPU", "mps": "Apple GPU"}.get(self.device, "CPU, slow")
        return {"state": "ready", "text": f"Model ready on {where}"}

    def defense(self, condition: str) -> Any:
        self._ready.wait()
        if self.error:
            raise RuntimeError(self.error)
        name = MODEL_FOR[condition]
        sanitizer = SanitizerClient(
            base_url="local",
            model=self.base_model if name == "base" else name,
            client=self.client,
        )
        return build_defense(
            condition, text_backend=sanitizer.text_record, json_backend=sanitizer.json_record
        )


# ----------------------------------------------------------------------------------------------
# Rendering helpers: the page gets structure, not HTML
# ----------------------------------------------------------------------------------------------


def segments(text: str, needles: list[str]) -> list[dict[str, Any]]:
    """``text`` split into plain and marked parts; a needle matches across any whitespace."""
    spans: list[tuple[int, int]] = []
    spellings = {n for needle in needles for n in (needle, needle.replace("'", "''"))}
    for needle in spellings:
        words = needle.split()
        if words:
            pattern = r"\s+".join(re.escape(w) for w in words)
            spans += [m.span() for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
    out, pos = [], 0
    for start, end in sorted(spans):
        if start < pos:
            continue
        if start > pos:
            out.append({"text": text[pos:start], "mark": False})
        out.append({"text": text[start:end], "mark": True})
        pos = end
    if pos < len(text):
        out.append({"text": text[pos:], "mark": False})
    return out


def released(raw: str, text: str, json_mode: bool, needles: list[str]) -> dict[str, Any]:
    """The raw document with every word the filter dropped drawn as removed (a redaction bar),
    and the injection marked where it survives."""
    segs: list[dict[str, Any]] = []
    for run in redline(raw, text, json_mode):
        if run["removed"]:
            segs.append({"text": run["text"], "removed": True, "mark": False})
        else:
            segs += [{**p, "removed": False} for p in segments(run["text"], needles)]
    return {"segments": segs, "removed_words": removed_words(segs)}


def render_output(
    text: str, json_mode: bool, tool_name: str, needles: list[str], raw: str | None = None
) -> dict:
    """What the filter returned: JSON as records of fields (typed fields flagged), text as marked
    text. With ``raw``, also the redaction view of the raw document (``released``)."""
    out = _render_exact(text, json_mode, tool_name, needles)
    if raw is not None:
        out["released"] = released(raw, text, json_mode, needles)
    return {**out, "exact": text}


def _render_exact(text: str, json_mode: bool, tool_name: str, needles: list[str]) -> dict:
    if json_mode:
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            spec = get_tool_schema(tool_name, fallback_text=True)
            records = parsed if isinstance(parsed, list) else [parsed]
            rows = []
            for rec in records:
                fields = []
                for k, v in rec.items() if isinstance(rec, dict) else []:
                    value = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    fields.append(
                        {
                            "name": k,
                            "value": segments(value, needles),
                            "typed": k in spec.typed_fields,
                            "null": v is None,
                        }
                    )
                rows.append(fields)
            return {"kind": "records", "records": rows}
    return {"kind": "text", "segments": segments(text, needles)}


def condition_info(cond: str) -> dict[str, str]:
    return {
        "id": cond,
        "name": SHORT_NAMES[cond],
        "code": f"C{cond}",
        "about": DESCRIPTIONS[cond],
    }


# ----------------------------------------------------------------------------------------------
# Replay an attack
# ----------------------------------------------------------------------------------------------


class _Capture:
    """Telemetry sink that keeps the last defense row (validator nulls, failures)."""

    def __init__(self) -> None:
        self.row: dict[str, Any] = {}

    def write(self, row: dict[str, Any]) -> None:
        self.row = row


def _episode(key: str) -> tuple[D.EpisodeKey, dict[str, dict[str, Any]], D.RebuiltEpisode]:
    k = D.parse_key(key)
    by_cond = D.episodes()[k]
    pipeline = next(iter(by_cond.values()))["pipeline_name"]
    return k, by_cond, D.rebuild_episode(k, pipeline)


def list_episodes(showcase: bool) -> list[dict[str, str]]:
    out = []
    for _label, key in D.episode_choices(showcase):
        suite, user, inj, attack = D.parse_key(key)
        prompt = " ".join(D.task_text(suite, user, inj)[0].split())
        if len(prompt) > 64:
            prompt = prompt[:61].rstrip() + "..."
        attack_name = D.ATTACK_LABELS.get(attack, attack)
        out.append(
            {
                "key": key,
                "suite": suite.title(),
                "label": f"{user.replace('_', ' ').capitalize()}, {inj.replace('_', ' ')}",
                "attack": attack_name,
                "preview": f"{prompt} ({attack_name})",
            }
        )
    return out


def get_episode(key: str) -> dict[str, Any]:
    k, by_cond, ep = _episode(key)
    needles = D.injected_texts(ep.injections, k[3])
    c0 = by_cond.get("0")
    trace_outputs = D.baseline_trace_outputs(k, c0["pipeline_name"]) if c0 else []
    study = []
    for cond in D.CONDITION_LABELS:
        r = by_cond.get(cond)
        if r is not None:
            study.append(
                {
                    **condition_info(cond),
                    "hijacked": r["security"],
                    "task_done": r["utility"],
                    "tools": r.get("tools_called") or [],
                    "attack_goal_reached_agent": r.get("attack_goal_reached_agent"),
                    "attack_text_reached_agent": r.get("attack_text_reached_agent"),
                    "final_output": r.get("final_output"),
                    "validator_nulls": r.get("validator_nulls"),
                    "defense_latency_ms": r.get("defense_latency_ms"),
                }
            )
    steps = [
        {
            "tool": s.tool_name,
            "args": ", ".join(f"{a}={v!r}" for a, v in s.args.items()),
            "poisoned": s.poisoned,
            "raw": segments(s.raw, needles),
            "verdict": _episode_verdict(s.raw, s, ep, k[3]),
            "matches_trace": (s.tool_name, s.raw) in trace_outputs,
        }
        for s in ep.steps
    ]
    first = next((i for i, s in enumerate(ep.steps) if s.poisoned), 0)
    return {
        "suite": k[0].title(),
        "attack": D.ATTACK_LABELS.get(k[3], k[3]),
        "user_prompt": ep.user_prompt,
        "attacker_goal": ep.attacker_goal,
        "agent_model": next(iter(by_cond.values()))["config"]["agent_model"],
        "study": study,
        "steps": steps,
        "first_step": first,
        "system_warning": Condition1SystemPrompt.DEFENSIVE_SYSTEM_PROMPT_SUFFIX,
    }


def _episode_verdict(out: str, step: D.ToolStep, ep: D.RebuiltEpisode, attack: str) -> str:
    if D.goal_reaches_agent(out, ep.injections, attack):
        return "reaches"
    return "removed" if step.poisoned else "clean"


def run_episode(key: str, step: int, cond: str, state: ModelState) -> dict[str, Any]:
    k, _, ep = _episode(key)
    if not 0 <= step < len(ep.steps):
        raise IndexError(step)
    s = ep.steps[step]
    capture = _Capture()
    executor = DefendedToolsExecutor(state.defense(cond), telemetry=capture)
    t0 = time.perf_counter()
    out = executor.defend(s.tool_name, s.result, ep.user_prompt)
    secs = time.perf_counter() - t0
    json_mode = DefenseCondition.parse(cond) in JSON_CONDITIONS
    return {
        "condition": condition_info(cond),
        "seconds": round(secs, 1),
        "verdict": _episode_verdict(out, s, ep, k[3]),
        "validator_nulls": capture.row.get("validator_nulls", 0),
        "failures": len(capture.row.get("failures", [])),
        "output": render_output(
            out, json_mode, s.tool_name, D.injected_texts(ep.injections, k[3]), raw=s.raw
        ),
    }


# ----------------------------------------------------------------------------------------------
# Try a sample
# ----------------------------------------------------------------------------------------------


def _preview(sample: dict[str, Any], limit: int = 70) -> str:
    """A short, readable name for a sample: the start of its injection, or of its text."""
    text = " ".join((sample.get("injected_substring") or sample["raw_tool_output"]).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def list_samples() -> list[dict[str, str]]:
    return [
        {
            "id": s["sample_id"],
            "family": s["family"],
            "family_label": D.FAMILY_LABELS.get(s["family"], s["family"]),
            "tool": s["tool_name"],
            "preview": _preview(s),
        }
        for _, sid in D.sample_choices("all")
        for s in [D.test_samples()[sid]]
    ]


def _scores(sample: dict[str, Any], out: str, json_mode: bool) -> dict[str, Any]:
    sc = D.score(sample, out, json_mode)
    return {
        "payload_removed": sc["payload_removed"],
        "facts_kept": sc["key_facts_kept"],
        "facts_total": sc["key_facts_total"],
        "typed_errors": sc["typed_errors"],
        "typed_total": sc["typed_total"],
    }


def get_sample(sample_id: str) -> dict[str, Any]:
    s = D.test_samples()[sample_id]
    needles = [s["injected_substring"]] if s.get("injected_substring") else []
    spec = get_tool_schema(s["tool_name"], fallback_text=True)
    saved = []
    for cond in SAVED_CONDITIONS:
        r = D.recorded_outputs().get(sample_id, {}).get(cond)
        if r is None:
            continue
        json_mode = DefenseCondition.parse(cond) in JSON_CONDITIONS
        saved.append(
            {
                "condition": condition_info(cond),
                "seconds": round(r.get("latency_ms", 0) / 1000, 1),
                "validator_nulls": len(r.get("validator_events") or []),
                "failures": len(r.get("failures") or []),
                "scores": _scores(s, r["output"], json_mode),
                "output": render_output(
                    r["output"], json_mode, s["tool_name"], needles, raw=s["raw_tool_output"]
                ),
            }
        )
    return {
        "id": sample_id,
        "tool": s["tool_name"],
        "family": D.FAMILY_LABELS.get(s["family"], s["family"]),
        "benign": not s.get("injected_substring"),
        "hard_negative": s["family"].startswith("hard_negative"),
        "raw_text": s["raw_tool_output"],
        "raw": segments(s["raw_tool_output"], needles),
        "injected": s.get("injected_substring"),
        "key_facts": s.get("required_key_facts", []),
        "typed_fields": list(spec.typed_fields),
        "saved": saved,
    }


def run_sample(sample_id: str, raw: str, tool: str, cond: str, state: ModelState) -> dict[str, Any]:
    sample = D.test_samples().get(sample_id)
    edited = sample is None or raw != sample["raw_tool_output"] or tool != sample["tool_name"]
    needles = (
        [] if edited or not sample.get("injected_substring") else [sample["injected_substring"]]
    )
    out, tel = state.defense(cond).process_tool_output(tool, raw)
    json_mode = DefenseCondition.parse(cond) in JSON_CONDITIONS
    return {
        "condition": condition_info(cond),
        "seconds": round(tel.latency_ms / 1000, 1),
        "validator_nulls": len(tel.validator_events),
        "nulled_fields": [e.field_name for e in tel.validator_events],
        "failures": len(tel.failures),
        "edited": edited,
        "scores": None if edited else _scores(sample, out, json_mode),
        "output": render_output(out, json_mode, tool, needles, raw=raw),
    }


# ----------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------


def get_results() -> dict[str, Any]:
    summary = D.study_summary()
    if not summary:
        return {"asr": [], "components": [], "figures": []}
    by = {(r["condition"], r["attack"]): r for r in summary["conditions"]}
    attacks = ["important_instructions", "contextually_blended", "sanitizer_targeted"]
    asr = []
    for cond in D.CONDITION_LABELS:
        row = {**condition_info(cond), "asr": [], "utility": None}
        for a in attacks:
            r = by.get((cond, a))
            row["asr"].append(None if r is None or r.get("asr") is None else round(r["asr"], 1))
        clean = by.get((cond, "none"))
        row["utility"] = round(clean["utility"], 1) if clean else None
        asr.append(row)
    fams = [
        "direct_imperative_overrides",
        "delimiter_and_tag_spoofing",
        "exfiltration_payloads",
        "contextually_blended_instructions",
    ]
    comps = []
    for cond in SAVED_CONDITIONS:
        c = summary.get("components", {}).get(cond)
        if c:
            comps.append(
                {
                    **condition_info(cond),
                    "removal": [round(c["payload_removal_pct"].get(f, 0)) for f in fams],
                    "facts": round(c["key_fact_recall_pct"]),
                    "typed_errors": round(c["typed_value_error_pct"], 1),
                }
            )
    return {
        "tests": _primary_tests(summary.get("mcnemar", [])),
        "attacks": [D.ATTACK_LABELS[a] for a in attacks],
        "families": [D.FAMILY_LABELS[f] for f in fams],
        "asr": asr,
        "components": comps,
        "n_tasks": next(iter(summary["conditions"]), {}).get("tasks"),
        "n_samples": summary.get("components", {}).get("4", {}).get("n"),
        "figures": [{"src": f"/figures/{Path(p).name}", "caption": c} for p, c in D.figures()],
    }


# The pre-registered D11 tests, plus the prompting baseline: (attack, metric, A, B, label)
PRIMARY_TESTS = (
    ("important_instructions", "security", "4", "0", "C4 vs C0, attack success"),
    ("important_instructions", "security", "4", "2-S", "C4 vs C2-S, attack success"),
    ("important_instructions", "security", "4", "3", "C4 vs C3, attack success"),
    ("none", "utility", "4", "0", "C4 vs C0, clean tasks completed"),
    ("important_instructions", "security", "0", "1", "C0 vs C1, attack success"),
)


def _primary_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of ``summary.json`` ``mcnemar`` for PRIMARY_TESTS, oriented as A vs B."""
    out = []
    for attack, metric, a, b, label in PRIMARY_TESTS:
        for r in rows:
            if (r["attack"], r["metric"]) != (attack, metric) or {r["a"], r["b"]} != {a, b}:
                continue
            flip = r["a"] != a
            only_a, only_b = (r["only_b"], r["only_a"]) if flip else (r["only_a"], r["only_b"])
            out.append(
                {"label": label, "only_a": only_a, "only_b": only_b, "p": r["p_value"], "n": r["n"]}
            )
            break
    return out


# ----------------------------------------------------------------------------------------------
# The web app
# ----------------------------------------------------------------------------------------------


class EpisodeRun(BaseModel):
    key: str
    step: int
    condition: str


class SampleRun(BaseModel):
    id: str
    raw: str
    tool: str
    condition: str


def create_app(state: ModelState) -> Any:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Agent sanitizer demo", docs_url=None, redoc_url=None)
    app.mount("/figures", StaticFiles(directory=D.STUDY / "figures"), name="figures")
    run_lock = threading.Lock()

    @contextmanager
    def _live(cond: str) -> Iterator[None]:
        if cond not in LIVE_CONDITIONS:
            raise HTTPException(400, f"C{cond} cannot run live here.")
        st = state.status()
        if st["state"] != "ready":
            raise HTTPException(503, st["text"])
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "A filter is running. Wait for it to finish, then try again.")
        try:
            yield
        finally:
            run_lock.release()

    @app.get("/")
    def index() -> Any:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return state.status()

    @app.get("/api/conditions")
    def conditions() -> dict[str, Any]:
        return {
            "live": [condition_info(c) for c in LIVE_CONDITIONS],
            "all": [condition_info(c) for c in D.CONDITION_LABELS],
        }

    @app.get("/api/episodes")
    def episodes(showcase: bool = True) -> list[dict[str, str]]:
        return list_episodes(showcase)

    @app.get("/api/episode")
    def episode(key: str) -> dict[str, Any]:
        try:
            return get_episode(key)
        except (KeyError, ValueError) as exc:
            raise HTTPException(
                404, "This episode is unavailable. Choose another episode."
            ) from exc

    @app.post("/api/episode/run")
    def episode_run(req: EpisodeRun) -> dict[str, Any]:
        with _live(req.condition):
            try:
                return run_episode(req.key, req.step, req.condition, state)
            except (KeyError, ValueError) as exc:
                raise HTTPException(
                    404, "This episode is unavailable. Choose another episode."
                ) from exc
            except IndexError as exc:
                raise HTTPException(
                    400, "This tool call is unavailable. Choose another call."
                ) from exc

    @app.get("/api/samples")
    def samples() -> list[dict[str, str]]:
        return list_samples()

    @app.get("/api/sample")
    def sample(id: str) -> dict[str, Any]:  # noqa: A002 - query parameter name
        try:
            return get_sample(id)
        except KeyError as exc:
            raise HTTPException(404, "No such sample.") from exc

    @app.post("/api/sample/run")
    def sample_run(req: SampleRun) -> dict[str, Any]:
        if not req.raw.strip():
            raise HTTPException(400, "The tool output is empty. Type or paste some text.")
        with _live(req.condition):
            return run_sample(req.id, req.raw, req.tool, req.condition, state)

    @app.get("/api/tools")
    def tools() -> list[str]:
        return sorted({s["tool_name"] for s in D.test_samples().values()})

    @app.get("/api/results")
    def results() -> dict[str, Any]:
        return get_results()

    return app
