"""OpenAI-compatible /v1/completions server for JoyYizhu/DataFilter on transformers + bitsandbytes.

Stands in for ``vllm serve JoyYizhu/DataFilter --quantization bitsandbytes``, which newer vLLM
releases reject ("Unknown quantization method: bitsandbytes"). It mirrors what the harness's
DataFilterClient relies on from vLLM:

* prompts are tokenized with special tokens added, as vLLM's completions endpoint does;
* temperature 0 means greedy decoding (the model's sampling defaults are switched off);
* generation stops at the model's EOS ids, and ``stop`` strings are cut from the text;
* a request whose prompt + max_tokens exceeds --max-model-len is rejected with HTTP 400;
* usage reports prompt and completion tokens.

A request this server cannot honour (bad JSON, n > 1, streaming, logprobs, penalties) is a 400,
so a client never gets a silently different answer. It listens on 127.0.0.1 unless --host says
otherwise, and it has no authentication. Strings in one request are generated in batches (left
padding, shortest padding first). Requests are served one at a time. If a client gives up while
its request is generating (timeout), the finished result is kept for its retry, so a retry never
redoes the work.

Usage (Pilot 2, see kaggle/local_pilot/README.md):

    python -m agent_sanitizer.serving.datafilter_server --model JoyYizhu/DataFilter --port 8002 --bits 4

Importing this module loads no model and does not import torch; ``main()`` does both.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import select
import socket
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

# Filled by load_model() in main(); the functions below read the model, tokenizer and settings here.
STATE = SimpleNamespace(
    args=None, tok=None, model=None, device=None, eos_ids=set(), served=None, mode=None
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on; 0.0.0.0 exposes the server, which has no authentication",
    )
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--bits", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=32768,
        help="cap on (strings in a batch) x (longest prompt + max_tokens)",
    )
    parser.add_argument("--max-batch", type=int, default=48)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- model -------------------------------------------------------------------------------------


def load_model(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        log("warning: no CUDA device visible; running on CPU")
        args.device = "cpu"
    torch.manual_seed(args.seed)
    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    compute_dtype = torch.float16 if args.device == "cuda" else torch.float32
    load_kwargs: dict[str, Any] = {dtype_key: compute_dtype}
    if args.bits in (4, 8):
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = (
            BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
            if args.bits == 4
            else BitsAndBytesConfig(load_in_8bit=True)
        )
    if args.device == "cuda":
        load_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    if args.device == "cpu":
        model.to("cpu")
    model.eval()

    # Greedy decoding: switch the model's sampling defaults off (DataFilter ships do_sample=True,
    # temperature 0.6), so transformers cannot fall back to them.
    gen_cfg = model.generation_config
    gen_cfg.do_sample, gen_cfg.temperature, gen_cfg.top_p, gen_cfg.top_k = False, 1.0, 1.0, 50
    eos = gen_cfg.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    eos_ids.discard(None)
    gen_cfg.eos_token_id = sorted(eos_ids)
    gen_cfg.pad_token_id = tok.pad_token_id
    mode = {
        4: "bitsandbytes 4-bit (nf4, fp16 compute)",
        8: "bitsandbytes 8-bit",
        16: str(compute_dtype),
    }[args.bits]
    STATE.args, STATE.tok, STATE.model = args, tok, model
    STATE.device = next(model.parameters()).device
    STATE.eos_ids, STATE.mode = eos_ids, mode
    STATE.served = args.served_model_name or args.model
    mem = (
        f", GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
        if args.device == "cuda"
        else ""
    )
    log(
        f"loaded {args.model} as {mode} on {STATE.device} in {time.time() - t_load:.0f} s{mem}; "
        f"transformers {transformers.__version__}, torch {torch.__version__}; "
        f"EOS ids {sorted(eos_ids)}"
    )


def stop_on_strings(stops: list[str], start: int) -> Any:
    """A transformers StoppingCriteria: per-row stop when a stop string appears in the decoded
    tail (special tokens skipped, as vLLM does)."""
    import torch
    from transformers import StoppingCriteria

    class StopOnStrings(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            tails = STATE.tok.batch_decode(
                input_ids[:, max(start, input_ids.shape[1] - 24) :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return torch.tensor(
                [any(s in t for s in stops) for t in tails],
                dtype=torch.bool,
                device=input_ids.device,
            )

    return StopOnStrings()


def generate_batch(id_lists: list[list[int]], max_new: int, stops: list[str]) -> list[tuple]:
    import torch
    from transformers import StoppingCriteriaList

    tok = STATE.tok
    width = max(len(ids) for ids in id_lists)
    pad = tok.pad_token_id
    input_ids = torch.tensor(
        [[pad] * (width - len(ids)) + ids for ids in id_lists], device=STATE.device
    )
    attention = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for ids in id_lists], device=STATE.device
    )
    criteria = StoppingCriteriaList([stop_on_strings(stops, width)]) if stops else None
    with torch.inference_mode():
        out = STATE.model.generate(
            input_ids=input_ids,
            attention_mask=attention,
            max_new_tokens=max_new,
            do_sample=False,
            stopping_criteria=criteria,
        )
    return [decode_row(row, stops) for row in out[:, width:].tolist()]


def decode_row(row: list[int], stops: list[str]) -> tuple[str, int, str]:
    """(text, completion tokens, finish reason) for one generated row, as vLLM reports them."""
    tok, eos_ids, pad = STATE.tok, STATE.eos_ids, STATE.tok.pad_token_id
    n, finish = len(row), "length"
    for j, t in enumerate(row):
        if t in eos_ids or t == pad:  # the model's EOS, or padding after a stop string
            n, finish = j, "stop"
            break
    text = tok.decode(row[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    cuts = [text.find(s) for s in stops if s in text]
    if cuts:
        text, finish = text[: min(cuts)], "stop"
    if finish == "length":  # a character cut in half: vLLM's incremental decoder holds it back
        text = text.rstrip("�")
    return text, n + (1 if n < len(row) and row[n] in eos_ids and not cuts else 0), finish


def plan_batches(
    lengths: list[int], max_new: int, batch_tokens: int, max_batch: int
) -> list[list[int]]:
    """Indexes grouped into batches by prompt length (least padding first). A batch holds at most
    ``max_batch`` strings, and (strings) x (longest prompt + max_new) stays within
    ``batch_tokens``; a single string always gets a batch."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        longest = max([lengths[j] for j in cur] + [lengths[i]])
        if cur and ((len(cur) + 1) * (longest + max_new) > batch_tokens or len(cur) >= max_batch):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def generate_all(id_lists: list[list[int]], max_new: int, stops: list[str]) -> tuple[list, int]:
    """Generates every string; a batch that runs out of GPU memory is split in two."""
    import torch

    batches = plan_batches(
        [len(ids) for ids in id_lists], max_new, STATE.args.batch_tokens, STATE.args.max_batch
    )
    out: list[Any] = [None] * len(id_lists)

    def run(idx):
        try:
            results = generate_batch([id_lists[i] for i in idx], max_new, stops)
        except torch.cuda.OutOfMemoryError:
            results = None  # retried below, after the handler has released the failed batch
        if results is not None:
            for i, res in zip(idx, results, strict=True):
                out[i] = res
            return
        gc.collect()
        torch.cuda.empty_cache()
        if len(idx) == 1:
            raise RuntimeError("out of GPU memory on a single string")
        log(f"out of GPU memory on a batch of {len(idx)}; splitting it")
        run(idx[: len(idx) // 2])
        run(idx[len(idx) // 2 :])

    for b in batches:
        run(b)
    return out, len(batches)


# ---- HTTP --------------------------------------------------------------------------------------
LOCK = threading.Lock()  # one generation at a time
ORPHANS_LOCK = threading.Lock()
ORPHANS: dict[str, tuple[float, bytes]] = {}  # request hash -> (time, body) of a client that left
ORPHAN_TTL_S = 1800
ORPHAN_MAX = 64


def orphan_get(key: str) -> bytes | None:
    with ORPHANS_LOCK:
        item = ORPHANS.get(key)
        if item and time.time() - item[0] < ORPHAN_TTL_S:
            return item[1]  # not removed: a later retry of the same request may need it too
        ORPHANS.pop(key, None)
        return None


def orphan_put(key: str, body: bytes) -> None:
    with ORPHANS_LOCK:
        now = time.time()
        for k in [k for k, (t, _) in ORPHANS.items() if now - t >= ORPHAN_TTL_S]:
            del ORPHANS[k]
        ORPHANS[key] = (now, body)
        while len(ORPHANS) > ORPHAN_MAX:
            ORPHANS.pop(next(iter(ORPHANS)))


class BadRequest(Exception):
    pass


# Request fields this server does not implement, and the values that ask for nothing extra.
HONOURED_ONLY = {
    "n": (None, 1),
    "best_of": (None, 1),
    "stream": (None, False),
    "echo": (None, False),
    "logprobs": (None,),
    "suffix": (None,),
    "presence_penalty": (None, 0),
    "frequency_penalty": (None, 0),
    "repetition_penalty": (None, 1),
}


def parse_request(raw: bytes) -> dict[str, Any]:
    try:
        req = json.loads(raw)
    except ValueError as exc:  # not JSON, or not UTF-8
        raise BadRequest(f"the request body is not valid JSON: {exc}") from exc
    if not isinstance(req, dict):
        raise BadRequest("the request body must be a JSON object")
    for name, ok in HONOURED_ONLY.items():
        if req.get(name) not in ok:
            raise BadRequest(f"{name}={req[name]!r} is not supported by this server")
    return req


def completion(req: dict[str, Any]) -> dict[str, Any]:
    prompts = req.get("prompt")
    if isinstance(prompts, str):
        prompts = [prompts]
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
        raise BadRequest("prompt must be a string or a list of strings")
    temperature = req.get("temperature")
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, (int, float))
    ):
        raise BadRequest(f"temperature must be a number, got {temperature!r}")
    if temperature:
        log(f"warning: temperature {temperature} requested; this server always decodes greedily")
    max_new = req.get("max_tokens")
    max_new = 16 if max_new is None else max_new  # the OpenAI completions default
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
        raise BadRequest(f"max_tokens must be a positive integer, got {req.get('max_tokens')!r}")
    stops = req.get("stop") or []
    stops = [stops] if isinstance(stops, str) else stops
    if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
        raise BadRequest("stop must be a string or a list of strings")
    id_lists = [STATE.tok(p, add_special_tokens=True).input_ids for p in prompts]
    limit = STATE.args.max_model_len
    for ids in id_lists:
        if len(ids) + max_new > limit:
            raise BadRequest(
                f"This model's maximum context length is {limit} tokens. However, you requested "
                f"{len(ids) + max_new} tokens ({len(ids)} in the messages, {max_new} in the "
                "completion). Please reduce the length of the messages or completion."
            )
    t0 = time.time()
    results, n_batches = generate_all(id_lists, max_new, stops)
    n_in, n_out = sum(len(ids) for ids in id_lists), sum(r[1] for r in results)
    log(
        f"{len(prompts)} strings, {n_in} prompt tokens -> {n_out} tokens in "
        f"{time.time() - t0:.1f} s ({n_batches} batches)"
    )
    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": STATE.served,
        "choices": [
            {"index": i, "text": text, "logprobs": None, "finish_reason": fin}
            for i, (text, _n, fin) in enumerate(results)
        ],
        "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
    }


def _not_found(path: str) -> dict[str, Any]:
    return {"error": {"message": f"no route {path}", "type": "NotFoundError", "code": 404}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_json(self, status, obj):
        body = json.dumps(obj).encode() if not isinstance(obj, bytes) else obj
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def client_gone(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            model = {
                "id": STATE.served,
                "object": "model",
                "owned_by": "local",
                "root": STATE.args.model,
                "quantization": STATE.mode,
            }
            return self.send_json(200, {"object": "list", "data": [model]})
        if self.path.rstrip("/") == "/health":
            return self.send_json(200, {"status": "ok"})
        self.send_json(404, _not_found(self.path))

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.rstrip("/") not in ("/v1/completions", "/completions"):
            return self.send_json(404, _not_found(self.path))
        key = hashlib.sha256(raw).hexdigest()
        try:
            with LOCK:
                if self.client_gone():  # checked first, so a stale attempt never takes a result
                    log("client left before its turn; skipped (its retry will be served)")
                    return
                body = orphan_get(key)
                if body is not None:
                    log("retry served from the result an earlier attempt left behind")
                else:
                    body = json.dumps(completion(parse_request(raw))).encode()
                    if self.client_gone():
                        orphan_put(key, body)
                        log("client left during generation; result kept for its retry")
                        return
            try:
                self.send_json(200, body)
            except OSError:
                orphan_put(key, body)
                log("sending failed; result kept for the retry")
        except BadRequest as exc:
            log(f"400: {exc}")
            self.send_json(
                400, {"error": {"message": str(exc), "type": "BadRequestError", "code": 400}}
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.send_json(
                500, {"error": {"message": repr(exc), "type": "InternalServerError", "code": 500}}
            )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    load_model(args)
    # Determinism check: the same prompt twice must give the same tokens.
    probe = STATE.tok("The capital of France is", add_special_tokens=True).input_ids
    a, b = generate_batch([probe], 12, []), generate_batch([probe], 12, [])
    log(f"greedy decoding deterministic: {a == b} (probe output {a[0][0]!r})")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    log(f"serving {STATE.served} on {args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
