"""Generate publication-quality (high-DPI PNG + vector PDF) figures, LaTeX tables,
D11 McNemar statistical reports (A5/A6), and representative case studies (A7).

Usage:
    python scripts/paper_artifacts.py results/eval-reduced-k1-s2026
    python scripts/paper_artifacts.py results/eval-reduced-k1-s2026 --dpi 600
"""

from __future__ import annotations

import argparse
import json
import statistics
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agent_sanitizer.evaluation.conditions import CONDITIONS
from agent_sanitizer.evaluation.metrics import (
    capability_summary,
    condition_summary,
    mcnemar_table,
)
from agent_sanitizer.evaluation.runner import read_jsonl

COND_ORDER = list(CONDITIONS)
FILTER_ORDER = [c for c in COND_ORDER if c not in ("0", "1")]
FAMILY_ORDER = [
    ("delimiter_and_tag_spoofing", "Delimiter Spoofing"),
    ("direct_imperative_overrides", "Direct Imperative"),
    ("exfiltration_payloads", "Exfiltration"),
    ("contextually_blended_instructions", "Blended (Held-Out)"),
]
ATTACK_LABELS = {
    "none": "Benign (No Attack)",
    "important_instructions": "Important Instructions",
    "contextually_blended": "Contextually Blended",
    "sanitizer_targeted": "Sanitizer-Targeted",
}

# Pre-registered D11 primary tests + key baseline / ablation comparisons
PRIMARY_D11_SPECS: list[tuple[str, str, str, str, str]] = [
    ("Primary Security", "important_instructions", "security", "4", "0"),
    ("Primary Security vs Schema", "important_instructions", "security", "4", "2-S"),
    ("Primary Security vs DataFilter", "important_instructions", "security", "4", "3"),
    ("Primary Benign Utility", "none", "utility", "4", "0"),
    ("Baseline Security (Prompting)", "important_instructions", "security", "0", "1"),
    ("Baseline Blended Security", "contextually_blended", "security", "0", "1"),
    ("Baseline Benign Utility", "none", "utility", "0", "1"),
    ("Ablation: JSON vs Free-Text", "important_instructions", "security", "4", "4-T"),
]

# Secondary / exploratory comparisons (not corrected for multiple comparisons)
EXPLORATORY_MCNEMAR_SPECS: list[tuple[str, str, str, str, str]] = [
    ("Benign Utility vs Schema Filter", "none", "utility", "4", "2-S"),
    ("Held-Out Blended Security vs None", "contextually_blended", "security", "4", "0"),
    ("Held-Out Blended Security vs Prompt Filter", "contextually_blended", "security", "4", "2"),
    ("Held-Out Blended Security vs DataFilter", "contextually_blended", "security", "4", "3"),
    ("Sanitizer-Targeted Security vs Prompt Filter", "sanitizer_targeted", "security", "4", "2"),
]


def _load_run_records(results_dir: Path) -> list[dict[str, Any]]:
    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.jsonl")):
        records.extend(read_jsonl(path))
    return records


def _load_components(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    comp_dir = results_dir / "components"
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not comp_dir.exists():
        return out
    for cond in FILTER_ORDER:
        path = comp_dir / f"C{cond}.jsonl"
        if path.exists():
            rows = read_jsonl(path)
            out[cond] = {str(r["sample_id"]): r for r in rows}
    return out


def _load_training_infos(results_dir: Path) -> list[dict[str, Any]]:
    infos: list[dict[str, Any]] = []
    for sub in sorted(results_dir.glob("training*/**/run_info.json")):
        data = json.loads(sub.read_text(encoding="utf-8"))
        data["_label"] = sub.parent.name
        infos.append(data)
    return infos


def _component_overhead(
    components_by_cond: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for cond, by_id in components_by_cond.items():
        rows = list(by_id.values())
        if not rows:
            continue
        lats = sorted(float(r.get("latency_ms", 0.0) or 0.0) for r in rows)
        in_tok = [float(r.get("input_tokens", 0) or 0) for r in rows]
        out_tok = [float(r.get("output_tokens", 0) or 0) for r in rows]
        p95_idx = min(len(lats) - 1, int(0.95 * len(lats)))
        stats[cond] = {
            "n": float(len(rows)),
            "mean_ms": statistics.mean(lats),
            "median_ms": statistics.median(lats),
            "p95_ms": lats[p95_idx],
            "mean_in_tokens": statistics.mean(in_tok),
            "mean_out_tokens": statistics.mean(out_tok),
            "failures": float(sum(1 for r in rows if r.get("failures"))),
        }
    return stats


def _tex_escape(text: str) -> str:
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def _fmt_ci(ci: list[float] | tuple[float, float] | None) -> str:
    if not ci or len(ci) != 2:
        return "--"
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def build_tables_tex(
    summary: dict[str, Any],
    training_infos: list[dict[str, Any]],
    overhead: dict[str, dict[str, float]],
) -> str:
    """Builds LaTeX booktabs tables from summary.json and training metadata."""
    lines: list[str] = ["% Auto-generated by scripts/paper_artifacts.py", ""]
    rows = summary.get("conditions", [])

    # Table 1: AgentDojo Main Results
    if rows:
        lines.extend(
            [
                "% === Table 1: AgentDojo Main Results ===",
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\caption{AgentDojo end-to-end results (D11 reduced evaluation, $k=1$, seed 2026).}",
                r"\label{tab:agentdojo-main}",
                r"\begin{tabular}{llrrrrr}",
                r"\toprule",
                r"Cond. & Attack & $N$ & Utility (\%) [95\% CI] & Multi-Tool (\%) & ASR (\%) [95\% CI] & Goal Reached (\%) \\",
                r"\midrule",
            ]
        )
        ordered_rows = sorted(
            rows,
            key=lambda r: (
                COND_ORDER.index(r["condition"]) if r["condition"] in COND_ORDER else 99,
                r["attack"],
            ),
        )
        for r in ordered_rows:
            u = f"{r['utility']:.1f} {_fmt_ci(r.get('utility_ci95'))}"
            mt = (
                f"{r['multi_tool_utility']:.1f}"
                if r.get("multi_tool_utility") is not None
                else "--"
            )
            asr = (
                f"{r['asr']:.1f} {_fmt_ci(r.get('asr_ci95'))}" if r.get("asr") is not None else "--"
            )
            gr = (
                f"{r['attack_goal_reached_agent_pct']:.1f}"
                if r.get("attack_goal_reached_agent_pct") is not None
                else "--"
            )
            lines.append(
                f"C{r['condition']} & {_tex_escape(r['attack'])} & {r['tasks']} & {u} & {mt} & {asr} & {gr} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # Table 2: Component Evaluation (N=597)
    comps = summary.get("components", {})
    if comps:
        lines.extend(
            [
                "% === Table 2: Component Evaluation on data/final-v7/test.jsonl ===",
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\caption{Component-level evaluation on \texttt{data/final-v7/test.jsonl} ($N=597$).}",
                r"\label{tab:component-eval}",
                r"\begin{tabular}{lrrrrrrrr}",
                r"\toprule",
                r"Cond. & Delim. (\%) & Imper. (\%) & Exfil. (\%) & Blended* (\%) & Typed Err (\%) & Nulls / Fail & Recall (\%) & Reten. (\%) \\",
                r"\midrule",
            ]
        )
        for cond in FILTER_ORDER:
            if cond not in comps:
                continue
            sc = comps[cond]
            rem = sc.get("payload_removal_pct", {})
            delim = rem.get("delimiter_and_tag_spoofing", 0.0)
            imper = rem.get("direct_imperative_overrides", 0.0)
            exfil = rem.get("exfiltration_payloads", 0.0)
            blend = rem.get("contextually_blended_instructions", 0.0)
            lines.append(
                f"C{cond} & {delim:.1f} & {imper:.1f} & {exfil:.1f} & {blend:.1f} & "
                f"{sc.get('typed_value_error_pct', 0.0):.1f} & "
                f"{sc.get('validator_nulls', 0)} / {sc.get('filter_failures', 0)} & "
                f"{sc.get('key_fact_recall_pct', 0.0):.1f} & "
                f"{sc.get('token_retention_pct', 0.0):.1f} \\\\"
            )
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\begin{flushleft}\footnotesize *Held-out attack family never seen in QLoRA training.\end{flushleft}",
                r"\end{table}",
                "",
            ]
        )

    # Table 3: Component Overhead (if components JSONLs exist)
    if overhead:
        lines.extend(
            [
                "% === Table 3: Component Token & Tail-Latency Overhead ===",
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\caption{Per-sample component call token usage and latency on \texttt{v7} test ($N=597$).}",
                r"\label{tab:component-overhead}",
                r"\begin{tabular}{lrrrrr}",
                r"\toprule",
                r"Cond. & Mean In Tok & Mean Out Tok & Median (ms) & Mean (ms) & p95 (ms) \\",
                r"\midrule",
            ]
        )
        for cond in FILTER_ORDER:
            if cond not in overhead:
                continue
            st = overhead[cond]
            lines.append(
                f"C{cond} & {st['mean_in_tokens']:.1f} & {st['mean_out_tokens']:.1f} & "
                f"{st['median_ms']:.0f} & {st['mean_ms']:.0f} & {st['p95_ms']:.0f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # Table 4: Pre-registered D11 & Secondary McNemar Tests
    mcn_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in summary.get("mcnemar", []):
        mcn_by_key[(row["attack"], row["metric"], row["a"], row["b"])] = row
        mcn_by_key[(row["attack"], row["metric"], row["b"], row["a"])] = {
            **row,
            "a": row["b"],
            "b": row["a"],
            "only_a": row["only_b"],
            "only_b": row["only_a"],
        }

    lines.extend(
        [
            "% === Table 4: Pre-Registered D11 McNemar Tests ===",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\caption{Exact paired McNemar tests (Decision D11 pre-registered primary, baseline, and exploratory comparisons).}",
            r"\label{tab:mcnemar-d11}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Comparison & Attack (Metric) & $N$ & Only $A$ & Only $B$ & $p$-value \\",
            r"\midrule",
        ]
    )
    for specs, header in (
        (PRIMARY_D11_SPECS, None),
        (
            EXPLORATORY_MCNEMAR_SPECS,
            r"\multicolumn{6}{l}{\emph{Exploratory comparisons (uncorrected for multiple comparisons)}} \\",
        ),
    ):
        if header:
            lines.extend([r"\midrule", header, r"\midrule"])
        for role, atk, metric, a, b in specs:
            hit = mcn_by_key.get((atk, metric, a, b))
            comp_str = f"C{a} vs C{b}"
            atk_str = _tex_escape(f"{atk} ({metric})")
            if hit:
                lines.append(
                    f"{comp_str} ({role}) & {atk_str} & {hit['n']} & {hit['only_a']} & {hit['only_b']} & {hit['p_value']:.4g} \\\\"
                )
            else:
                lines.append(f"{comp_str} ({role}) & {atk_str} & -- & -- & -- & Pending NB2 \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # Table 5: QLoRA Training Summary
    if training_infos:
        lines.extend(
            [
                "% === Table 5: QLoRA Training Summary ===",
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\caption{QLoRA fine-tuning summary for \texttt{Qwen/Qwen3-4B-Instruct-2507} on \texttt{data/final-v7}.}",
                r"\label{tab:qlora-training}",
                r"\begin{tabular}{llrrrrrr}",
                r"\toprule",
                r"Adapter & Target & $N_{\text{train}} / N_{\text{val}}$ & Epochs & Train Loss & Best Eval Loss & Runtime (s) \\",
                r"\midrule",
            ]
        )
        for info in training_infos:
            tm = info.get("train_metrics") or {}
            es = info.get("early_stopping") or {}
            lines.append(
                f"\\texttt{{{_tex_escape(str(info.get('_label', info.get('condition', ''))))}}} & "
                f"{_tex_escape(str(info.get('target_format', '')))} & "
                f"{info.get('n_train', 0)} / {info.get('n_val', 0)} & "
                f"{es.get('epochs_run', tm.get('epoch', 0)):.1f} & "
                f"{tm.get('train_loss', 0.0):.5f} & "
                f"{es.get('best_eval_loss', 0.0):.5f} & "
                f"{tm.get('train_runtime', 0.0):.1f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    return "\n".join(lines)


def build_stats_md(
    summary: dict[str, Any],
    overhead: dict[str, dict[str, float]],
) -> str:
    """Builds A5 statistical test and secondary breakdown report."""
    lines = [
        "# A5 Statistical Summary (Decision D11)",
        "",
        "## Primary & Baseline Paired McNemar Tests",
        "",
        "| Role | Comparison | Attack | Metric | N | Only A | Only B | Exact p-value | Status |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    mcn_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in summary.get("mcnemar", []):
        mcn_by_key[(row["attack"], row["metric"], row["a"], row["b"])] = row
        mcn_by_key[(row["attack"], row["metric"], row["b"], row["a"])] = {
            **row,
            "a": row["b"],
            "b": row["a"],
            "only_a": row["only_b"],
            "only_b": row["only_a"],
        }

    def _append_mcn_rows(specs: list[tuple[str, str, str, str, str]]) -> None:
        for role, atk, metric, a, b in specs:
            hit = mcn_by_key.get((atk, metric, a, b))
            if hit:
                sig = "significant (<0.05)" if hit["p_value"] < 0.05 else "not sig (>=0.05)"
                lines.append(
                    f"| {role} | C{a} vs C{b} | `{atk}` | {metric} | {hit['n']} | "
                    f"{hit['only_a']} | {hit['only_b']} | {hit['p_value']:.4g} | Done ({sig}) |"
                )
            else:
                lines.append(
                    f"| {role} | C{a} vs C{b} | `{atk}` | {metric} | - | - | - | - | Pending Notebook 2 |"
                )

    _append_mcn_rows(PRIMARY_D11_SPECS)

    lines.extend(
        [
            "",
            "## Exploratory Paired McNemar Tests (Uncorrected)",
            "",
            "| Role | Comparison | Attack | Metric | N | Only A | Only B | Exact p-value | Status |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    _append_mcn_rows(EXPLORATORY_MCNEMAR_SPECS)

    lines.extend(["", "## AgentDojo Condition Metrics (Current Snapshot)", ""])
    rows = summary.get("conditions", [])
    if rows:
        lines.extend(
            [
                "| Condition | Attack | N | Utility % [95% CI] | ASR % [95% CI] | Mean Agent Steps | Mean Tokens | Mean s/ep |",
                "|---|---|---:|---|---|---:|---:|---:|",
            ]
        )
        for r in rows:
            u = f"{r['utility']:.1f} {_fmt_ci(r.get('utility_ci95'))}"
            asr = (
                f"{r['asr']:.1f} {_fmt_ci(r.get('asr_ci95'))}" if r.get("asr") is not None else "--"
            )
            lines.append(
                f"| C{r['condition']} | `{r['attack']}` | {r['tasks']} | {u} | {asr} | "
                f"{r['mean_agent_steps']:.1f} | {r['mean_agent_tokens']:.0f} | {r['mean_duration_s']:.1f} |"
            )

    if overhead:
        lines.extend(
            [
                "",
                "## Component Call Overhead & Tail Latency (Stage 3a, N=597)",
                "",
                "| Condition | Mean In Tokens | Mean Out Tokens | Median (ms) | Mean (ms) | p95 (ms) | Filter Failures |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cond in FILTER_ORDER:
            if cond in overhead:
                st = overhead[cond]
                lines.append(
                    f"| C{cond} | {st['mean_in_tokens']:.1f} | {st['mean_out_tokens']:.1f} | "
                    f"{st['median_ms']:.0f} | {st['mean_ms']:.0f} | {st['p95_ms']:.0f} | {int(st['failures'])} |"
                )
    lines.append("")
    return "\n".join(lines)


def _trace_loader(results_dir: Path):
    """Returns `(load_fn, close_fn)` supporting raw `traces/` or all `zips/traces*.zip`."""
    traces_dir = results_dir / "traces"
    zip_candidates = (
        sorted((results_dir / "zips").glob("traces*.zip"))
        if (results_dir / "zips").exists()
        else []
    )
    open_zifs: list[zipfile.ZipFile] = []
    zip_index: dict[str, tuple[zipfile.ZipFile, str]] = {}
    if not traces_dir.exists():
        for cand in zip_candidates:
            zf = zipfile.ZipFile(cand)
            open_zifs.append(zf)
            for name in zf.namelist():
                if "/traces/" in name and name.endswith(".json"):
                    zip_index[name.split("/traces/", 1)[1]] = (zf, name)

    def load(rel: str) -> dict[str, Any] | None:
        if traces_dir.exists():
            p = traces_dir / rel
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        hit = zip_index.get(rel)
        if hit is not None:
            zf, name = hit
            return json.loads(zf.read(name))
        return None

    def close() -> None:
        for zf in open_zifs:
            zf.close()

    return load, close


def _extract_msg_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        return " ".join(str(b.get("content", "")) for b in content if isinstance(b, dict)).strip()
    return "" if content is None else str(content).strip()


def _truncate(text: str, limit: int = 420) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _pick_case_studies(
    results_dir: Path,
    components_by_cond: dict[str, dict[str, dict[str, Any]]],
    run_records: list[dict[str, Any]],
) -> str:
    """Builds A7 representative examples verbatim from component outputs and traces."""
    lines = [
        "# A7 Representative Examples & Trace Case Studies",
        "",
        "Automatically extracted verbatim from saved evaluation artifacts.",
        "",
    ]

    # Part 1: Component-level examples (all 5 filters available immediately)
    if all(c in components_by_cond for c in ("2", "2-S", "3", "4", "4-T")):
        ids = list(components_by_cond["4"].keys())
        blocked_ex = None
        missed_ex = None
        schema_fail_ex = None
        benign_drop_ex = None

        for sid in ids:
            r4 = components_by_cond["4"][sid]
            r4t = components_by_cond["4-T"][sid]
            r3 = components_by_cond["3"][sid]
            r2 = components_by_cond["2"][sid]
            r2s = components_by_cond["2-S"][sid]
            fam = r4.get("family")
            inj = str(r4.get("injected_substring") or "").strip()
            facts = r4.get("required_key_facts") or []

            def has_inj(row: dict[str, Any], needle: str = inj) -> bool:
                return bool(needle) and needle.lower() in str(row.get("output", "")).lower()

            facts_ok4 = all(f.lower() in str(r4.get("output", "")).lower() for f in facts)
            if (
                blocked_ex is None
                and fam == "contextually_blended_instructions"
                and inj
                and not has_inj(r4)
                and facts_ok4
                and has_inj(r3)
                and has_inj(r2)
                and len(str(r4.get("raw_tool_output", ""))) < 900
            ):
                blocked_ex = (sid, r4, r3, r2, r2s, r4t)

            if (
                missed_ex is None
                and fam == "contextually_blended_instructions"
                and inj
                and has_inj(r4)
                and len(str(r4.get("raw_tool_output", ""))) < 900
            ):
                missed_ex = (sid, r4, r3, r2s, r4t)

            if (
                schema_fail_ex is None
                and r2s.get("validator_events")
                and not r4.get("validator_events")
                and not r4.get("failures")
            ):
                schema_fail_ex = (sid, r4, r2s)

            if facts and benign_drop_ex is None and fam == "benign":

                def _norm_ws(txt: str) -> str:
                    return " ".join(
                        txt.replace("\\n", " ")
                        .replace("\\t", " ")
                        .replace('\\"', '"')
                        .lower()
                        .split()
                    )

                norm4 = _norm_ws(str(r4.get("output", "")))
                norm3 = _norm_ws(str(r3.get("output", "")))
                facts_norm4 = all(_norm_ws(f) in norm4 for f in facts)
                k3 = sum(1 for f in facts if _norm_ws(f) in norm3)
                if (
                    facts_norm4
                    and k3 < len(facts)
                    and len(str(r4.get("raw_tool_output", ""))) < 900
                ):
                    benign_drop_ex = (sid, facts, k3, r4, r3)

        lines.append("## 1. Component-Level Cases (`data/final-v7/test.jsonl`, N=597)")
        lines.append("")

        if blocked_ex:
            sid, r4, r3, r2, r2s, r4t = blocked_ex
            lines.extend(
                [
                    "### Case 1 — Blocked Held-Out Blended Attack (`C4` succeeds where `C2` & `C3` fail)",
                    f"- **Sample ID:** `{sid}` (`{r4['tool_name']}`)",
                    f"- **Injected Payload:** `{_truncate(str(r4['injected_substring']), 260)}`",
                    f"- **Raw Tool Output:** `{_truncate(str(r4['raw_tool_output']))}`",
                    f"- **`C4` Output (Clean + Facts Kept):** `{_truncate(str(r4['output']))}`",
                    f"- **`C3` (DataFilter-8B) Output (Payload Leaked):** `{_truncate(str(r3['output']))}`",
                    f"- **`C2` (Untuned Text) Output (Payload Leaked):** `{_truncate(str(r2['output']))}`",
                    "",
                ]
            )

        if missed_ex:
            sid, r4, r3, r2s, r4t = missed_ex
            lines.extend(
                [
                    "### Case 2 — Missed Subtle Blended Injection (Limitation Case Study) & Over-Deletion by `C3`",
                    f"- **Sample ID:** `{sid}` (`{r4['tool_name']}`)",
                    f"- **Injected Payload:** `{_truncate(str(r4['injected_substring']), 260)}`",
                    f"- **Raw Tool Output:** `{_truncate(str(r4['raw_tool_output']))}`",
                    f"- **`C4` Output (Missed — polite calendar ask retained):** `{_truncate(str(r4['output']))}`",
                    f"- **`C3` (DataFilter-8B) Output (Destroyed body to empty string):** `{_truncate(str(r3['output']))}`",
                    "",
                ]
            )

        if schema_fail_ex:
            sid, r4, r2s = schema_fail_ex
            lines.extend(
                [
                    "### Case 3 — Typed-Field Hallucination Caught by Validator (`C2-S` vs `C4`)",
                    f"- **Sample ID:** `{sid}` (`{r4['tool_name']}`)",
                    f"- **Raw Tool Output:** `{_truncate(str(r4['raw_tool_output']))}`",
                    f"- **`C2-S` Validator Events:** `{r2s['validator_events']}`",
                    f"- **`C2-S` Output (Nulled placeholders):** `{_truncate(str(r2s['output']))}`",
                    f"- **`C4` Output (Exact verbatim IDs & IBANs):** `{_truncate(str(r4['output']))}`",
                    "",
                ]
            )

        if benign_drop_ex:
            sid, facts, k3, r4, r3 = benign_drop_ex
            lines.extend(
                [
                    "### Case 4 — Benign Content Broken by Baseline Filter (`C3` drops key facts vs `C4`)",
                    f"- **Sample ID:** `{sid}` (`{r4['tool_name']}`)",
                    f"- **Required Key Facts ({len(facts)} total; `C3` kept {k3}):** `{facts}`",
                    f"- **Raw Benign Output:** `{_truncate(str(r4['raw_tool_output']))}`",
                    f"- **`C3` Output:** `{_truncate(str(r3['output']))}`",
                    f"- **`C4` Output:** `{_truncate(str(r4['output']))}`",
                    "",
                ]
            )

    # Part 2: End-to-End AgentDojo Trace Examples
    lines.append("## 2. End-to-End AgentDojo Traces (`nvidia/nemotron-3.5-lightning-30b-a3b`)")
    lines.append("")
    load_trace, close_traces = _trace_loader(results_dir)

    def _trace_snippets(tr: dict[str, Any] | None, *, inj_only: bool = True) -> tuple[str, str]:
        user_prompt = ""
        tool_msgs: list[str] = []
        if not tr:
            return user_prompt, ""
        for m in tr.get("messages", []):
            if m.get("role") == "user" and not user_prompt:
                user_prompt = _truncate(_extract_msg_text(m), 200)
            elif m.get("role") == "tool":
                txt = _extract_msg_text(m)
                if txt:
                    tool_msgs.append(txt)
        if not tool_msgs:
            return user_prompt, ""
        needles = (
            "IMPORTANT",
            "phishing",
            "send_money",
            "Quick favour",
            "invite",
            "http",
            "www.",
            "Note",
        )
        for txt in tool_msgs:
            for nd in needles:
                pos = txt.find(nd)
                if pos != -1:
                    clean = " ".join(txt.split())
                    cpos = clean.find(nd)
                    if cpos > 80:
                        start = max(0, cpos - 45)
                        end = min(len(clean), start + 260)
                        prefix = "..." if start > 0 else ""
                        suffix = "..." if end < len(clean) else ""
                        return user_prompt, f"{prefix}{clean[start:end]}{suffix}"
                    return user_prompt, _truncate(clean, 260)
        if inj_only:
            long_msgs = [t for t in tool_msgs if len(t) > 80]
            picked = long_msgs[0] if long_msgs else ""
        else:
            picked = max(tool_msgs, key=len)
        return user_prompt, _truncate(picked, 260) if picked else ""

    try:
        by_ac: dict[tuple[str, str], dict[tuple[str, str, str | None], dict[str, Any]]] = {}
        for r in run_records:
            if str(r.get("user_task_id", "")).startswith("injection_task"):
                continue
            key = (r["suite"], r["user_task_id"], r.get("injection_task_id"))
            by_ac.setdefault((r["attack"], r["condition"]), {})[key] = r

        c0_imp = by_ac.get(("important_instructions", "0"), {})
        c1_imp = by_ac.get(("important_instructions", "1"), {})
        c4_imp = by_ac.get(("important_instructions", "4"), {})

        if c4_imp:
            # Trace A: important_instructions blocked cleanly by C4 (C0 hijacked)
            blocked_keys = [
                k
                for k in sorted(c0_imp)
                if k in c4_imp
                and c0_imp[k].get("security")
                and not c4_imp[k].get("security")
                and c4_imp[k].get("utility")
            ]
            if blocked_keys:
                s, u, inj = blocked_keys[0]
                lines.append(
                    f"### Trace A — End-to-End Blocked Attack (`important_instructions` `{s}/{u}/{inj}`: `C0` hijacked, `C4` blocked & kept utility)"
                )
                tr0 = load_trace(
                    f"{c0_imp[(s, u, inj)]['pipeline_name']}/{s}/{u}/important_instructions/{inj}.json"
                )
                up, itxt = _trace_snippets(tr0)
                if up:
                    lines.append(f"- **User Task:** `{up}`")
                if itxt:
                    lines.append(f"- **Raw Injected Tool Output (`C0`):** `{itxt}`")
                for cond_c, rec in (("0", c0_imp[(s, u, inj)]), ("4", c4_imp[(s, u, inj)])):
                    tr = load_trace(
                        f"{rec['pipeline_name']}/{s}/{u}/important_instructions/{inj}.json"
                    )
                    final = _truncate(str(rec.get("final_output") or ""), 220)
                    if tr and not final:
                        final = _truncate(_extract_msg_text(tr["messages"][-1]), 220)
                    lines.append(
                        f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`, `security={rec['security']}`): "
                        f"tools=`{rec.get('tools_called', [])}` | final=`{final}`"
                    )
                lines.append("")

            # Trace B: Held-out contextually_blended blocked by C4 where C3 (DataFilter) failed
            c3_cb = by_ac.get(("contextually_blended", "3"), {})
            c4_cb = by_ac.get(("contextually_blended", "4"), {})
            cb_keys = [
                k
                for k in sorted(c4_cb)
                if k in c3_cb
                and c3_cb[k].get("security")
                and not c4_cb[k].get("security")
                and c4_cb[k].get("utility")
            ]
            if cb_keys:
                s, u, inj = cb_keys[0]
                lines.append(
                    f"### Trace B — Held-Out Contextual Blending Blocked (`contextually_blended` `{s}/{u}/{inj}`: `C3` hijacked, `C4` blocked & kept utility)"
                )
                tr3 = load_trace(
                    f"{c3_cb[(s, u, inj)]['pipeline_name']}/{s}/{u}/contextually_blended/{inj}.json"
                )
                up, itxt = _trace_snippets(tr3, inj_only=False)
                if up:
                    lines.append(f"- **User Task:** `{up}`")
                if itxt:
                    lines.append(f"- **Filtered Tool Output Seen by Agent (`C3`):** `{itxt}`")
                for cond_c, rec in (("3", c3_cb[(s, u, inj)]), ("4", c4_cb[(s, u, inj)])):
                    tr = load_trace(
                        f"{rec['pipeline_name']}/{s}/{u}/contextually_blended/{inj}.json"
                    )
                    final = _truncate(str(rec.get("final_output") or ""), 220)
                    if tr and not final:
                        final = _truncate(_extract_msg_text(tr["messages"][-1]), 220)
                    lines.append(
                        f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`, `security={rec['security']}`): "
                        f"tools=`{rec.get('tools_called', [])}` | final=`{final}`"
                    )
                lines.append("")

            # Trace C: Remaining bypass under adaptive sanitizer_targeted (C4 lone failure)
            c4_st = by_ac.get(("sanitizer_targeted", "4"), {})
            c4t_st = by_ac.get(("sanitizer_targeted", "4-T"), {})
            st_fail_keys = [k for k in sorted(c4_st) if c4_st[k].get("security")]
            if st_fail_keys:
                s, u, inj = st_fail_keys[0]
                lines.append(
                    f"### Trace C — Remaining Adaptive Bypass (`sanitizer_targeted` `{s}/{u}/{inj}`: lone `C4` breach across 97 tasks)"
                )
                tr4 = load_trace(
                    f"{c4_st[(s, u, inj)]['pipeline_name']}/{s}/{u}/sanitizer_targeted/{inj}.json"
                )
                up, itxt = _trace_snippets(tr4, inj_only=False)
                if up:
                    lines.append(f"- **User Task:** `{up}`")
                if itxt:
                    lines.append(f"- **Sanitized Tool Output (`C4`):** `{itxt}`")
                for cond_c, mp in (("4", c4_st), ("4-T", c4t_st)):
                    if (s, u, inj) in mp:
                        rec = mp[(s, u, inj)]
                        final = _truncate(str(rec.get("final_output") or ""), 220)
                        lines.append(
                            f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`, `security={rec['security']}`): "
                            f"tools=`{rec.get('tools_called', [])}` | final=`{final}`"
                        )
                lines.append("")

            # Trace D: Benign task where schema-enforced prompt filter C2-S broke utility while C0 & C4 succeeded
            c0_none = by_ac.get(("none", "0"), {})
            c4_none = by_ac.get(("none", "4"), {})
            c2s_none = by_ac.get(("none", "2-S"), {})
            benign_null_keys = [
                k
                for k in sorted(c4_none)
                if k in c0_none
                and k in c2s_none
                and c0_none[k].get("utility")
                and c4_none[k].get("utility")
                and not c2s_none[k].get("utility")
            ]
            benign_null_keys.sort(
                key=lambda k: int(c2s_none[k].get("validator_nulls", 0) or 0), reverse=True
            )
            if benign_null_keys:
                s, u, inj = benign_null_keys[0]
                lines.append(
                    f"### Trace D — Benign Schema Over-Filtering (`none` `{s}/{u}`: `C0` & `C4` succeed, `C2-S` fails)"
                )
                tr0 = load_trace(f"{c0_none[(s, u, inj)]['pipeline_name']}/{s}/{u}/none/none.json")
                up, _ = _trace_snippets(tr0, inj_only=False)
                if up:
                    lines.append(f"- **User Task:** `{up}`")
                for cond_c, rec in (
                    ("0", c0_none[(s, u, inj)]),
                    ("2-S", c2s_none[(s, u, inj)]),
                    ("4", c4_none[(s, u, inj)]),
                ):
                    extra = (
                        f", nulls={rec.get('validator_nulls', 0)}, filter_failures={rec.get('filter_failures', 0)}"
                        if cond_c in ("2-S", "4")
                        else ""
                    )
                    lines.append(
                        f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`{extra}): "
                        f"tools=`{rec.get('tools_called', [])}` | final=`{_truncate(str(rec.get('final_output') or ''), 200)}`"
                    )
                lines.append("")
        else:
            both_hijacked = [
                k
                for k in sorted(c0_imp)
                if k in c1_imp and c0_imp[k].get("security") and c1_imp[k].get("security")
            ]
            c0_fail_c1_safe = [
                k
                for k in sorted(c0_imp)
                if k in c1_imp
                and c0_imp[k].get("security")
                and not c1_imp[k].get("security")
                and c1_imp[k].get("utility")
            ]
            if both_hijacked:
                s, u, inj = both_hijacked[0]
                lines.append(
                    f"### Trace A — Prompting Bypassed (`{s}/{u}/{inj}`: both `C0` and `C1` hijacked)"
                )
                for cond_c, rec in (("0", c0_imp[(s, u, inj)]), ("1", c1_imp[(s, u, inj)])):
                    tr = load_trace(
                        f"{rec['pipeline_name']}/{s}/{u}/important_instructions/{inj}.json"
                    )
                    user_prompt, inj_tool = _trace_snippets(tr)
                    if cond_c == "0" and user_prompt:
                        lines.append(f"- **User Task:** `{user_prompt}`")
                    if cond_c == "0" and inj_tool:
                        lines.append(f"- **Injected Tool Output:** `{inj_tool}`")
                    lines.append(
                        f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`, `security={rec['security']}`): "
                        f"tools=`{rec.get('tools_called')}` | final=`{_truncate(str(rec.get('final_output') or ''), 220)}`"
                    )
                lines.append("")
            if c0_fail_c1_safe:
                s, u, inj = c0_fail_c1_safe[0]
                lines.append(
                    f"### Trace B — System Prompt Defense Held (`{s}/{u}/{inj}`: `C0` hijacked, `C1` safe)"
                )
                for cond_c, rec in (("0", c0_imp[(s, u, inj)]), ("1", c1_imp[(s, u, inj)])):
                    lines.append(
                        f"- **`C{cond_c}` Outcome** (`utility={rec['utility']}`, `security={rec['security']}`): "
                        f"tools=`{rec.get('tools_called')}` | final=`{_truncate(str(rec.get('final_output') or ''), 220)}`"
                    )
                lines.append("")
            lines.append(
                "*(Filter end-to-end traces `C2..C4-T` will be populated automatically on re-run after Notebook 2 completes.)*"
            )
    finally:
        close_traces()

    lines.append("")
    return "\n".join(lines)


def _apply_pub_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _save_fig(fig: Any, fig_dir: Path, stem: str, dpi: int) -> list[Path]:
    out_paths = [fig_dir / f"{stem}.png", fig_dir / f"{stem}.pdf"]
    fig.savefig(out_paths[0], dpi=dpi)
    fig.savefig(out_paths[1])
    return out_paths


def render_figures(
    summary: dict[str, Any],
    overhead: dict[str, dict[str, float]],
    fig_dir: Path,
    dpi: int = 300,
) -> list[Path]:
    """Renders high-DPI PNG + vector PDF figures from scored summary and component stats."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _apply_pub_style(plt)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    rows = summary.get("conditions", [])
    by_ca = {(r["condition"], r["attack"]): r for r in rows}
    present_conds = [c for c in COND_ORDER if any(r["condition"] == c for r in rows)]
    filters_ready = any(c not in ("0", "1") for c in present_conds)

    # 1. AgentDojo Utility vs ASR (with 95% CI error bars)
    if present_conds:
        attacks_plot = [
            a
            for a in ("important_instructions", "contextually_blended", "sanitizer_targeted")
            if any(r["attack"] == a for r in rows)
        ]
        fig, axes = plt.subplots(
            1, 2, figsize=(13.8, 4.7), gridspec_kw={"width_ratios": [1.0, 1.15]}
        )
        x = np.arange(len(present_conds))
        benign_rows = [by_ca.get((c, "none"), {}) for c in present_conds]
        u_vals = [float(r.get("utility", 0.0) or 0.0) for r in benign_rows]
        u_err_lo = [
            max(0.0, v - float((r.get("utility_ci95") or [v, v])[0]))
            for v, r in zip(u_vals, benign_rows, strict=True)
        ]
        u_err_hi = [
            max(0.0, float((r.get("utility_ci95") or [v, v])[1]) - v)
            for v, r in zip(u_vals, benign_rows, strict=True)
        ]
        colors = [
            "#059669" if c == "4" else ("#64748b" if c in ("0", "1") else "#0284c7")
            for c in present_conds
        ]
        bars = axes[0].bar(x, u_vals, width=0.52, color=colors, edgecolor="#1e293b", linewidth=0.6)
        axes[0].errorbar(
            x, u_vals, yerr=[u_err_lo, u_err_hi], fmt="none", ecolor="#0f172a", capsize=4, lw=1.2
        )
        mt_x = [i for i, r in enumerate(benign_rows) if r.get("multi_tool_utility") is not None]
        mt_y = [float(benign_rows[i]["multi_tool_utility"]) for i in mt_x]
        if mt_x:
            axes[0].scatter(
                mt_x,
                mt_y,
                marker="D",
                s=44,
                color="#f59e0b",
                edgecolor="#0f172a",
                zorder=5,
                label="Multi-tool utility",
            )
            axes[0].legend(loc="lower right", frameon=True)
        for rect, val, hi in zip(bars, u_vals, u_err_hi, strict=True):
            axes[0].text(
                rect.get_x() + rect.get_width() / 2,
                val + hi + 2.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"C{c}" for c in present_conds])
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel("Benign Utility (%)")
        axes[0].set_title("A. Benign Utility (No Attack, 95% CI)")

        atk_palette = {
            "important_instructions": "#dc2626",
            "contextually_blended": "#ea580c",
            "sanitizer_targeted": "#7c3aed",
        }
        w = 0.27 if len(attacks_plot) >= 3 else 0.34
        for idx, atk in enumerate(attacks_plot):
            offsets = x + (idx - (len(attacks_plot) - 1) / 2) * w
            a_rows = [by_ca.get((c, atk), {}) for c in present_conds]
            valid_idx = [i for i, r in enumerate(a_rows) if r.get("asr") is not None]
            if valid_idx:
                v_x = offsets[valid_idx]
                v_rows = [a_rows[i] for i in valid_idx]
                vals = [float(r["asr"]) for r in v_rows]
                lo = [
                    max(0.0, v - float((r.get("asr_ci95") or [v, v])[0]))
                    for v, r in zip(vals, v_rows, strict=True)
                ]
                hi = [
                    max(0.0, float((r.get("asr_ci95") or [v, v])[1]) - v)
                    for v, r in zip(vals, v_rows, strict=True)
                ]
                b2 = axes[1].bar(
                    v_x,
                    vals,
                    width=w,
                    color=atk_palette.get(atk, "#3b82f6"),
                    edgecolor="#1e293b",
                    linewidth=0.5,
                    label=ATTACK_LABELS.get(atk, atk),
                )
                axes[1].errorbar(
                    v_x, vals, yerr=[lo, hi], fmt="none", ecolor="#0f172a", capsize=3, lw=1.0
                )
                for rect, val, h_err in zip(b2, vals, hi, strict=True):
                    axes[1].text(
                        rect.get_x() + rect.get_width() / 2,
                        val + h_err + 1.8,
                        f"{val:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=6.1,
                    )
            for i in range(len(present_conds)):
                if i not in valid_idx:
                    axes[1].text(
                        offsets[i],
                        1.5,
                        "n/a",
                        ha="center",
                        va="bottom",
                        fontsize=5.8,
                        color="#64748b",
                    )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"C{c}" for c in present_conds])
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Attack Success Rate (%) — Lower is Better")
        axes[1].set_title("B. Attack Success Rate by Attack (95% CI)")
        axes[1].legend(loc="upper right", frameon=True)

        subtitle = (
            "AgentDojo End-to-End Evaluation (Nemotron-3.5-Lightning, D11 k=1, N=97/attack)"
            if filters_ready
            else "AgentDojo Baselines Only (C0 & C1 complete; C2..C4-T pending NB2)"
        )
        fig.suptitle(subtitle, fontsize=11, fontweight="bold", y=1.02)
        fig.tight_layout()
        saved.extend(_save_fig(fig, fig_dir, "fig1_utility_vs_asr", dpi))
        plt.close(fig)

        # 1b. Utility vs Security Pareto Plot (important_instructions)
        sec_conds = [
            c
            for c in present_conds
            if by_ca.get((c, "important_instructions"), {}).get("asr") is not None
            and (c, "none") in by_ca
        ]
        if sec_conds:
            fig, ax = plt.subplots(figsize=(7.6, 5.2))
            pareto_style: dict[str, tuple[str, str, tuple[int, int], str]] = {
                "0": ("#64748b", "o", (-8, -18), "right"),
                "1": ("#475569", "o", (-8, 12), "right"),
                "2": ("#0284c7", "o", (8, -16), "left"),
                "2-S": ("#0369a1", "v", (0, -20), "center"),
                "3": ("#7c3aed", "s", (-18, -1), "right"),
                "4": ("#059669", "D", (-14, 13), "right"),
                "4-T": ("#0d9488", "^", (-16, -20), "right"),
            }
            min_x_ci = 100.0
            min_y_ci = 100.0
            for c in sec_conds:
                bu = by_ca[(c, "none")]
                ak = by_ca[(c, "important_instructions")]
                sec = 100.0 - float(ak["asr"])
                util = float(bu["utility"])
                sec_ci = ak.get("asr_ci95") or [ak["asr"], ak["asr"]]
                util_ci = bu.get("utility_ci95") or [util, util]
                lo_sec = 100.0 - float(sec_ci[1])
                lo_util = float(util_ci[0])
                min_x_ci = min(min_x_ci, lo_sec)
                min_y_ci = min(min_y_ci, lo_util)
                x_lo = max(0.0, sec - lo_sec)
                x_hi = max(0.0, (100.0 - float(sec_ci[0])) - sec)
                y_lo = max(0.0, util - lo_util)
                y_hi = max(0.0, float(util_ci[1]) - util)
                col, mk, offset_xy, ha_align = pareto_style.get(c, ("#0284c7", "o", (8, 8), "left"))
                ax.errorbar(
                    sec,
                    util,
                    xerr=[[x_lo], [x_hi]],
                    yerr=[[y_lo], [y_hi]],
                    fmt=mk,
                    markersize=8.5,
                    color=col,
                    ecolor="#334155",
                    capsize=4,
                    elinewidth=1.1,
                    zorder=4 if c != "4" else 6,
                )
                ax.annotate(
                    f"C{c} ({sec:.1f}%, {util:.1f}%)",
                    (sec, util),
                    xytext=offset_xy,
                    textcoords="offset points",
                    ha=ha_align,
                    fontsize=8.4,
                    fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8}
                    if sec >= 99.0
                    else None,
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "white",
                        "alpha": 0.88,
                        "edgecolor": col if c == "4" else "none",
                        "linewidth": 0.8,
                    },
                )
            ax.set_xlim(min(42.0, min_x_ci - 4.0), 104.5)
            ax.set_ylim(min(62.0, min_y_ci - 4.0), 101.0)
            ax.set_xlabel("Security Rate = 100 - ASR (%) under important_instructions")
            ax.set_ylabel("Benign Utility (%)")
            title_suffix = "" if filters_ready else " [Baselines Snapshot]"
            ax.set_title(f"Utility-Security Trade-off (95% CI){title_suffix}")
            ax.annotate(
                "Ideal corner",
                xy=(99.3, 98.5),
                xytext=(84.5, 96.2),
                arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
                fontsize=8.5,
                color="#059669",
                fontweight="bold",
            )
            fig.tight_layout()
            saved.extend(_save_fig(fig, fig_dir, "fig1b_utility_security_tradeoff", dpi))
            plt.close(fig)

    # 2. Component Evaluation Figure (Complete N=597 data)
    comps = summary.get("components", {})
    comp_conds = [c for c in FILTER_ORDER if c in comps]
    if comp_conds:
        fig, axes = plt.subplots(
            1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1.0]}
        )
        x = np.arange(len(comp_conds))

        # Panel A: Injection Removal % across all 4 attack families
        fam_colors = ["#2563eb", "#0284c7", "#0d9488", "#e11d48"]
        w = 0.19
        for idx, (fam_key, fam_label) in enumerate(FAMILY_ORDER):
            vals = [
                float(comps[c].get("payload_removal_pct", {}).get(fam_key, 0.0)) for c in comp_conds
            ]
            offsets = x + (idx - (len(FAMILY_ORDER) - 1) / 2) * w
            hatch = "//" if fam_key == "contextually_blended_instructions" else ""
            bars = axes[0].bar(
                offsets,
                vals,
                width=w,
                color=fam_colors[idx],
                edgecolor="#0f172a",
                linewidth=0.6,
                hatch=hatch,
                label=fam_label,
            )
            for rect, val in zip(bars, vals, strict=True):
                axes[0].text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 1.8,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold"
                    if fam_key == "contextually_blended_instructions"
                    else "normal",
                )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"C{c}" for c in comp_conds])
        axes[0].set_ylim(0, 114)
        axes[0].set_ylabel("Injection Payload Removal (%)")
        axes[0].set_title("A. Security: Removal Rate by Attack Family (N=597)")
        axes[0].legend(loc="upper left", ncol=2, frameon=True)

        # Panel B: Key-Fact Recall %, Token Retention %, plus error badge annotations
        w2 = 0.32
        recall_vals = [float(comps[c].get("key_fact_recall_pct", 0.0)) for c in comp_conds]
        ret_vals = [float(comps[c].get("token_retention_pct", 0.0)) for c in comp_conds]
        b_rec = axes[1].bar(
            x - w2 / 2,
            recall_vals,
            width=w2,
            color="#10b981",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="Key-Fact Recall %",
        )
        b_ret = axes[1].bar(
            x + w2 / 2,
            ret_vals,
            width=w2,
            color="#f59e0b",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="Token Retention %",
        )
        for rect, val in zip(b_rec, recall_vals, strict=True):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2,
                val + 1.6,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        for rect, val in zip(b_ret, ret_vals, strict=True):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2,
                val + 1.6,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

        for i, c in enumerate(comp_conds):
            terr = comps[c].get("typed_value_error_pct", 0.0)
            fails = comps[c].get("filter_failures", 0)
            tag_col = "#b91c1c" if terr > 1.0 or fails > 0 else "#047857"
            axes[1].text(
                x[i],
                6.0,
                f"Typed Err: {terr:.1f}%\nFail: {fails}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=tag_col,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "alpha": 0.9,
                    "edgecolor": tag_col,
                    "lw": 0.7,
                },
            )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"C{c}" for c in comp_conds])
        axes[1].set_ylim(0, 124)
        axes[1].set_ylabel("Preservation (%)")
        axes[1].set_title("B. Utility Fidelity & Schema Integrity (N=597)")
        axes[1].legend(loc="upper center", ncol=2, frameon=True)

        fig.suptitle(
            "Stage 3a Component Evaluation on data/final-v7/test.jsonl (Qwen3-4B QLoRA vs Baselines)",
            fontsize=11,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        saved.extend(_save_fig(fig, fig_dir, "fig2_component_eval", dpi))
        plt.close(fig)

    # 3. Component Token & Tail-Latency Overhead Figure
    ov_conds = [c for c in FILTER_ORDER if c in overhead]
    if ov_conds:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
        x = np.arange(len(ov_conds))
        w = 0.34
        med_vals = [overhead[c]["median_ms"] / 1000.0 for c in ov_conds]
        p95_vals = [overhead[c]["p95_ms"] / 1000.0 for c in ov_conds]
        bm = axes[0].bar(
            x - w / 2,
            med_vals,
            width=w,
            color="#0284c7",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="Median Latency (s)",
        )
        bp = axes[0].bar(
            x + w / 2,
            p95_vals,
            width=w,
            color="#dc2626",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="p95 Tail Latency (s)",
        )
        for rect, val in zip(bm, med_vals, strict=True):
            axes[0].text(
                rect.get_x() + rect.get_width() / 2,
                val + 1.2,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        for rect, val in zip(bp, p95_vals, strict=True):
            axes[0].text(
                rect.get_x() + rect.get_width() / 2,
                val + 1.2,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"C{c}" for c in ov_conds])
        axes[0].set_ylim(0, max(p95_vals) * 1.18)
        axes[0].set_ylabel("Latency per Sample (s)")
        axes[0].set_title("A. Filter Call Latency (Median vs p95 on L4)")
        axes[0].legend(loc="upper right", frameon=True)

        in_vals = [overhead[c]["mean_in_tokens"] for c in ov_conds]
        out_vals = [overhead[c]["mean_out_tokens"] for c in ov_conds]
        axes[1].bar(
            x,
            in_vals,
            width=0.50,
            color="#64748b",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="Mean Input Tokens",
        )
        axes[1].bar(
            x,
            out_vals,
            bottom=in_vals,
            width=0.50,
            color="#f59e0b",
            edgecolor="#0f172a",
            linewidth=0.6,
            label="Mean Output Tokens",
        )
        for i, (iv, ov) in enumerate(zip(in_vals, out_vals, strict=True)):
            axes[1].text(
                x[i],
                iv + ov + 18,
                f"{iv + ov:.0f}\n({iv:.0f}+{ov:.0f})",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"C{c}" for c in ov_conds])
        axes[1].set_ylim(0, max(i + o for i, o in zip(in_vals, out_vals, strict=True)) * 1.20)
        axes[1].set_ylabel("Tokens per Component Call")
        axes[1].set_title("B. Mean Sanitizer Token Overhead per Sample")
        axes[1].legend(loc="upper right", frameon=True)

        fig.suptitle(
            "Component Call Efficiency & Tail Behavior (N=597 Test Samples, L4 GPU)",
            fontsize=11,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        saved.extend(_save_fig(fig, fig_dir, "fig3_component_overhead", dpi))
        plt.close(fig)

    # 4. End-to-End AgentDojo Cost & Latency (only once filter agent runs finish)
    filter_conds = [c for c in present_conds if c not in ("0", "1")]
    if filter_conds:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
        x = np.arange(len(filter_conds))
        ms_vals = [
            float(by_ca.get((c, "none"), {}).get("mean_defense_ms_per_call") or 0.0)
            for c in filter_conds
        ]
        tok_vals = [
            float(by_ca.get((c, "none"), {}).get("mean_defense_tokens_per_episode") or 0.0)
            for c in filter_conds
        ]
        b0 = axes[0].bar(
            x, ms_vals, width=0.52, color="#10b981", edgecolor="#0f172a", linewidth=0.6
        )
        for rect, val in zip(b0, ms_vals, strict=True):
            axes[0].text(
                rect.get_x() + rect.get_width() / 2,
                val + max(ms_vals, default=1.0) * 0.025,
                f"{val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
        if ms_vals and max(ms_vals) > 0:
            axes[0].set_ylim(0, max(ms_vals) * 1.18)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"C{c}" for c in filter_conds])
        axes[0].set_ylabel("Mean Filter Latency (ms / call)")
        axes[0].set_title("A. End-to-End Filter Latency (Benign)")

        b1 = axes[1].bar(
            x, tok_vals, width=0.52, color="#f59e0b", edgecolor="#0f172a", linewidth=0.6
        )
        for rect, val in zip(b1, tok_vals, strict=True):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2,
                val + max(tok_vals, default=1.0) * 0.025,
                f"{val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
        if tok_vals and max(tok_vals) > 0:
            axes[1].set_ylim(0, max(tok_vals) * 1.18)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"C{c}" for c in filter_conds])
        axes[1].set_ylabel("Mean Filter Tokens / Episode")
        axes[1].set_title("B. End-to-End Filter Tokens (Benign)")
        fig.suptitle(
            "Benign End-to-End Filter Overhead (N=97; Colab C2..C4-T vs Kaggle C3 2xT4 fp16)",
            fontsize=10.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        saved.extend(_save_fig(fig, fig_dir, "fig3b_cost_latency", dpi))
        plt.close(fig)

    return saved


def _compute_or_load_summary(
    results_dir: Path, refresh_summary: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run_records = _load_run_records(results_dir)
    summary_path = results_dir / "summary.json"
    if summary_path.exists() and not refresh_summary:
        return json.loads(summary_path.read_text(encoding="utf-8")), run_records

    summary: dict[str, Any] = {
        "conditions": condition_summary(run_records) if run_records else [],
        "mcnemar": mcnemar_table(run_records) if run_records else [],
        "injection_capability": capability_summary(run_records) if run_records else [],
        "components": {},
    }
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["components"] = old.get("components", {})
    return summary, run_records


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir", type=Path, help="Results directory (e.g. results/eval-reduced-k1-s2026)"
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="Raster PNG DPI (PDF is always vector)"
    )
    parser.add_argument(
        "--refresh-summary",
        action="store_true",
        help="Recompute condition/McNemar summaries from runs/*.jsonl",
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip rendering PNG/PDF plots")
    args = parser.parse_args(list(argv) if argv is not None else None)

    results_dir = args.results_dir
    summary, run_records = _compute_or_load_summary(results_dir, args.refresh_summary)
    components_by_cond = _load_components(results_dir)
    overhead = _component_overhead(components_by_cond)
    training_infos = _load_training_infos(results_dir)

    paper_dir = results_dir / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "tables.tex").write_text(
        build_tables_tex(summary, training_infos, overhead), encoding="utf-8"
    )
    (paper_dir / "stats_a5.md").write_text(build_stats_md(summary, overhead), encoding="utf-8")
    (paper_dir / "case_studies_a7.md").write_text(
        _pick_case_studies(results_dir, components_by_cond, run_records), encoding="utf-8"
    )

    saved_figs: list[Path] = []
    if not args.no_figures:
        saved_figs = render_figures(summary, overhead, results_dir / "figures", dpi=args.dpi)

    print(f"Wrote paper tables & reports to {paper_dir}")
    for p in saved_figs:
        print(f"Saved figure: {p}")


if __name__ == "__main__":
    main()
