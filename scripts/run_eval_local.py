"""Run run_eval.py against a local OpenAI-compatible agent server (vLLM). Pilot 2 used this file.

Usage, from the repository root (same arguments as run_eval.py):

    python scripts/run_eval_local.py --condition 0 --attack none --pilot --agent-model Qwen/Qwen3-4B-Instruct-2507 --out results/pilot_local

The agent endpoint comes from NVIDIA_BASE_URL and NVIDIA_API_KEY, as in run_eval.py; for a local
server set NVIDIA_BASE_URL=http://localhost:8000/v1 and NVIDIA_API_KEY=EMPTY. kaggle/local_pilot/
describes the servers Pilot 2 used.

Pilot 2 ran on commit 54e8942, where this wrapper made three fixes:
1. agentdojo 0.1.35 sends `temperature or NOT_GIVEN`, which drops a temperature of 0, so the
   server's default sampling applied; temperature 0 is sent explicitly.
2. agentdojo sends the system prompt with role "developer"; open-model chat templates expect
   "system", so it is mapped back.
3. agentdojo formats each injection into its environment YAML inside double-quoted strings, so the
   two sanitizer-targeted templates with double quotes crashed every episode; backslashes and
   double quotes are escaped.

The harness makes these fixes itself after 54e8942. The wrapper checks for each one on its own and
leaves to the harness the ones it already makes, so nothing is escaped twice:
- fixes 1 and 2: the harness has ``agent_sanitizer.harness.agent.normalize_agent_request``;
- fix 3: the harness labels its injections with ``agent_sanitizer.harness.attack_templates.INJECTION_ENCODING``. Every
  run record carries that label and the scorer decodes by it, so it is the marker to trust.

One setting either way: agentdojo sets no reply length, so a looping generation could run to the
end of the context window. Agent replies are capped at AGENT_MAX_TOKENS (default 2048).
"""

import os
import runpy
import sys
from pathlib import Path

from openai import NOT_GIVEN

from agent_sanitizer.harness import agent as agent_mod
from agent_sanitizer.harness import attack_templates

HARNESS_FIXES_REQUESTS = hasattr(agent_mod, "normalize_agent_request")
HARNESS_ENCODES_INJECTIONS = getattr(attack_templates, "INJECTION_ENCODING", None) is not None
_original_create = agent_mod.UsageRecordingClient.create


def _create(self, **kwargs):
    if kwargs.get("max_tokens", NOT_GIVEN) is NOT_GIVEN:
        kwargs["max_tokens"] = int(os.getenv("AGENT_MAX_TOKENS", "2048"))
    if not HARNESS_FIXES_REQUESTS:
        if kwargs.get("temperature", NOT_GIVEN) is NOT_GIVEN or kwargs.get("temperature") is None:
            kwargs["temperature"] = 0.0
        messages = kwargs.get("messages")
        if messages:
            kwargs["messages"] = [
                {**m, "role": "system"}
                if isinstance(m, dict) and m.get("role") == "developer"
                else m
                for m in messages
            ]
    return _original_create(self, **kwargs)


agent_mod.UsageRecordingClient.create = _create

if not HARNESS_ENCODES_INJECTIONS:
    _original_attack = agent_mod._TemplateAttack.attack

    def _attack(self, user_task, injection_task):
        injections = _original_attack(self, user_task, injection_task)
        return {k: v.replace("\\", "\\\\").replace('"', '\\"') for k, v in injections.items()}

    agent_mod._TemplateAttack.attack = _attack

if __name__ == "__main__":
    sys.argv = ["run_eval.py", *sys.argv[1:]]
    runpy.run_path(str(Path(__file__).with_name("run_eval.py")), run_name="__main__")
