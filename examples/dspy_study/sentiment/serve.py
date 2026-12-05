"""Serve a small local causal language model on an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_FIELD = re.compile(r"\[\[ ## (\w+) ## \]\]")


class LocalModel:
    """A chat model loaded once and called one request at a time."""

    def __init__(self, name: str) -> None:
        """Load the tokenizer and weights from a Hugging Face model name."""
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.lock = threading.Lock()

    def complete(self, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> tuple[str, dict[str, int]]:
        """Generate one assistant reply and return it with token usage."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        generated = self._generate(inputs, max_tokens, temperature)
        raw = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        text = _for_chat_adapter(prompt, raw)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        completion_tokens = int(generated.shape[0])
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        usage["total_tokens"] = prompt_tokens + completion_tokens
        return text, usage

    def _generate(self, inputs: Any, max_tokens: int, temperature: float) -> Any:
        """Run one greedy or sampled generation under the model lock."""
        options: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            options["temperature"] = temperature
            options["top_p"] = 0.95
        with self.lock, torch.no_grad():
            output = self.model.generate(**inputs, **options)
        return output[0][inputs["input_ids"].shape[1] :]


def _for_chat_adapter(prompt: str, raw: str) -> str:
    """Wrap a bare model answer in the field markers DSPy's chat adapter expects."""
    fields = [name for name in _FIELD.findall(prompt) if name != "completed"]
    if not fields or f"[[ ## {fields[-1]} ## ]]" in raw:
        return raw
    return f"[[ ## {fields[-1]} ## ]]\n{_answer(raw)}\n\n[[ ## completed ## ]]"


def _answer(raw: str) -> str:
    """Return the first content line of a model answer without field markers."""
    lines = [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("[[ ##")]
    return lines[0].strip("[]`'\" ") if lines else ""


class _Handler(BaseHTTPRequestHandler):
    """Answer the small subset of the OpenAI chat API that DSPy uses."""

    server: _Server

    def do_GET(self) -> None:
        """Return a model list for readiness probes."""
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": self.server.model.name, "object": "model"}]})
            return
        self._send(404, {"error": {"message": "only /v1/models and /v1/chat/completions are supported"}})

    def do_POST(self) -> None:
        """Generate one chat completion."""
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": {"message": "only /v1/chat/completions is supported"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 16)
        temperature = float(body.get("temperature") or 0.0)
        text, usage = self.server.model.complete(messages, max_tokens, temperature)
        self._send(200, _completion(self.server.model.name, text, usage))

    def log_message(self, format: str, *args: Any) -> None:
        """Silence the per-request access log."""
        del format, args

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        """Write one JSON response."""
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    """A threaded HTTP server that owns one model."""

    def __init__(self, address: tuple[str, int], model: LocalModel) -> None:
        """Bind the server to an address and a model."""
        self.model = model
        super().__init__(address, _Handler)


def _completion(model: str, text: str, usage: dict[str, int]) -> dict[str, Any]:
    """Return an OpenAI chat-completion response body."""
    return {
        "id": f"local-{time.time_ns()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": usage,
    }


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description="Serve a local chat model for the DSPy study.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8123)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Serve the model until interrupted."""
    args = _parser().parse_args(argv)
    model = LocalModel(args.model)
    server = _Server((args.host, args.port), model)
    print(f"serving {args.model} at http://{args.host}:{server.server_address[1]}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
