#!/usr/bin/env python3
"""
Lightweight OpenAI-compatible server for Hugging Face .safetensors models.
Used by PixelChat's server.py when launching a model folder containing
config.json + *.safetensors.

Endpoints:
  GET  /health               -> 200 {"status": "ok"} once loaded
  POST /v1/chat/completions  -> OpenAI-compatible chat completions (SSE or JSON)
"""

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
except ImportError as exc:
    sys.stderr.write(
        f"Missing Python dependency for .safetensors models: {exc}\n"
        "Install with: pip install torch transformers safetensors accelerate\n"
    )
    sys.stderr.flush()
    sys.exit(1)

tokenizer = None
model = None
model_name = ""
max_ctx_limit = 4096
ready = False
gen_lock = threading.Lock()


def load_hf_model(model_path: str, max_gpu_mib: int = 0, max_cpu_mib: int = 0, max_ctx: int = 4096):
    global tokenizer, model, model_name, max_ctx_limit, ready
    model_name = model_path
    max_ctx_limit = max(512, int(max_ctx))
    sys.stderr.write(f"Loading tokenizer from {model_path}...\n")
    sys.stderr.flush()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (has_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if has_cuda else torch.float32)

    sys.stderr.write(
        f"Loading model tensors ({dtype}, cuda={has_cuda}, max_gpu={max_gpu_mib}MiB, max_cpu={max_cpu_mib}MiB, ctx={max_ctx_limit})...\n"
    )
    sys.stderr.flush()
    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    try:
        import accelerate  # noqa: F401
        if has_cuda:
            load_kwargs["device_map"] = "auto"
            mem_map = {}
            if max_gpu_mib > 0:
                mem_map[0] = f"{max_gpu_mib}MiB"
            if max_cpu_mib > 0:
                mem_map["cpu"] = f"{max_cpu_mib}MiB"
            if mem_map:
                load_kwargs["max_memory"] = mem_map
    except ImportError:
        pass

    m = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if "device_map" not in load_kwargs and has_cuda:
        m = m.to("cuda")
    m.eval()
    model = m
    ready = True
    sys.stderr.write("HTTP server listening\n")
    sys.stderr.flush()


def format_prompt(messages):
    # Normalize multimodal content lists to plain text for text-only CausalLM
    norm = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif p.get("type") == "image_url":
                    parts.append("[image omitted — vision not supported on transformers text backend]")
            content = "\n".join(parts)
        norm.append({"role": msg.get("role", "user"), "content": content})

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
    # Simple fallback template
    lines = []
    for m in norm:
        lines.append(f"{m['role'].capitalize()}: {m['content']}")
    lines.append("Assistant:")
    return "\n".join(lines)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            if ready:
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(503, {"status": "loading"})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "Not found"})
            return
        if not ready:
            self._send_json(503, {"error": "Model still loading"})
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        messages = payload.get("messages", [])
        stream = bool(payload.get("stream", False))
        max_new_tokens = int(payload.get("max_tokens") or max_ctx_limit)
        temperature = float(payload.get("temperature", 0.7))
        top_p = float(payload.get("top_p", 0.9))

        prompt_text = format_prompt(messages)
        device = next(model.parameters()).device
        reserved_out = min(4096, max(1024, int(max_ctx_limit * 0.4)))
        max_input_tokens = max(256, max_ctx_limit - reserved_out)
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        ).to(device)
        in_len = int(inputs["input_ids"].shape[1])
        dynamic_max_new = max(256, min(max_new_tokens, max_ctx_limit - in_len - 32))

        gen_kwargs = {
            **inputs,
            "max_new_tokens": dynamic_max_new,
            "do_sample": temperature > 0.0,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not stream:
            with gen_lock, torch.no_grad():
                out = model.generate(**gen_kwargs)
            new_tokens = out[0][inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            self._send_json(200, {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
            })
            return

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer

        def _generate():
            with gen_lock, torch.no_grad():
                model.generate(**gen_kwargs)

        t = threading.Thread(target=_generate, daemon=True)
        t.start()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        try:
            for chunk_text in streamer:
                if not chunk_text:
                    continue
                event = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": chunk_text},
                        "finish_reason": None,
                    }],
                }
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()

            done_event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }],
            }
            self.wfile.write(f"data: {json.dumps(done_event)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-gpu-mib", type=int, default=0)
    parser.add_argument("--max-cpu-mib", type=int, default=0)
    parser.add_argument("--max-ctx", type=int, default=4096)
    args = parser.parse_args()

    load_hf_model(args.model, args.max_gpu_mib, args.max_cpu_mib, args.max_ctx)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
