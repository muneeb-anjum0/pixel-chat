#!/usr/bin/env python3
"""
Lightweight OpenAI-compatible server for Hugging Face .safetensors models.
Used by PixelChat's server.py when launching a model folder containing
config.json + *.safetensors.

Features:
  - Dynamic GPU/RAM offloading via accelerate max_memory
  - Optional 4-bit quantization (--load-in-4bit via bitsandbytes)
  - Automatic vision/multimodal detection (AutoProcessor + AutoModelForImageTextToText)
  - Streaming SSE & JSON /v1/chat/completions
"""

import argparse
import base64
import io
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
processor = None
model = None
model_name = ""
is_multimodal = False
max_ctx_limit = 4096
ready = False
gen_lock = threading.Lock()


def detect_multimodal(model_path: str) -> bool:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if "vision_config" in cfg:
        return True
    archs = " ".join(cfg.get("architectures", [])).lower()
    return any(k in archs for k in ("conditionalgeneration", "imagetexttotext", "vision", "llava", "gemma3"))


def load_hf_model(
    model_path: str,
    max_gpu_mib: int = 0,
    max_cpu_mib: int = 0,
    max_ctx: int = 4096,
    load_in_4bit: bool = False,
):
    global tokenizer, processor, model, model_name, is_multimodal, max_ctx_limit, ready
    model_name = model_path
    max_ctx_limit = max(512, int(max_ctx))
    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (has_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if has_cuda else torch.float32)

    is_multimodal = detect_multimodal(model_path)
    sys.stderr.write(f"Loading tokenizer/processor from {model_path} (multimodal={is_multimodal})...\n")
    sys.stderr.flush()

    if is_multimodal:
        try:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        except Exception as e:
            sys.stderr.write(f"AutoProcessor fallback to text-only tokenizer: {e}\n")
            is_multimodal = False
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if load_in_4bit and has_cuda:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs.pop("torch_dtype", None)
            sys.stderr.write("Using 4-bit NF4 quantization (bitsandbytes)...\n")
        except ImportError:
            sys.stderr.write("bitsandbytes not installed — falling back to standard precision.\n")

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

    sys.stderr.write(
        f"Loading model tensors ({dtype}, cuda={has_cuda}, 4bit={load_in_4bit}, "
        f"max_gpu={max_gpu_mib}MiB, max_cpu={max_cpu_mib}MiB, ctx={max_ctx_limit})...\n"
    )
    sys.stderr.flush()

    m = None
    if is_multimodal and processor is not None:
        try:
            from transformers import AutoModelForImageTextToText
            m = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
        except Exception as e:
            sys.stderr.write(f"Multimodal loader failed, falling back to CausalLM: {e}\n")
            is_multimodal = False

    if m is None:
        try:
            m = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        except Exception as e:
            if load_kwargs.get("trust_remote_code"):
                sys.stderr.write(f"trust_remote_code=True failed ({e}); retrying with built-in transformers class...\n")
                sys.stderr.flush()
                retry_kwargs = dict(load_kwargs)
                retry_kwargs["trust_remote_code"] = False
                m = AutoModelForCausalLM.from_pretrained(model_path, **retry_kwargs)
            else:
                raise

    if "device_map" not in load_kwargs and has_cuda and "quantization_config" not in load_kwargs:
        m = m.to("cuda")
    m.eval()
    model = m
    ready = True
    sys.stderr.write("HTTP server listening\n")
    sys.stderr.flush()


def _decode_data_uri(uri: str):
    from PIL import Image
    if uri.startswith("data:") and "," in uri:
        b64 = uri.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    raise ValueError("Unsupported image URL format (expected data URI)")


def prepare_inputs(messages, max_input_tokens: int, device):
    images = []
    norm = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif p.get("type") == "image_url" and is_multimodal and processor is not None:
                    url = (p.get("image_url") or {}).get("url", "")
                    try:
                        img = _decode_data_uri(url)
                        images.append(img)
                        parts.append({"type": "image"})
                    except Exception:
                        parts.append({"type": "text", "text": "[image could not be decoded]"})
                elif p.get("type") == "image_url":
                    parts.append({"type": "text", "text": "[image omitted]"})
            if is_multimodal and images:
                norm.append({"role": msg.get("role", "user"), "content": parts})
            else:
                text_only = "\n".join(x.get("text", "") for x in parts if x.get("type") == "text")
                norm.append({"role": msg.get("role", "user"), "content": text_only})
        else:
            norm.append({"role": msg.get("role", "user"), "content": content})

    if is_multimodal and processor is not None and images:
        prompt_text = processor.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
        return processor(text=prompt_text, images=images, return_tensors="pt").to(device)

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
    else:
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in norm]
        lines.append("Assistant:")
        prompt_text = "\n".join(lines)

    return tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)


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
            self._send_json(200 if ready else 503, {"status": "ok" if ready else "loading"})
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

        try:
            device = next(model.parameters()).device
            reserved_out = min(4096, max(1024, int(max_ctx_limit * 0.4)))
            max_input_tokens = max(256, max_ctx_limit - reserved_out)
            inputs = prepare_inputs(messages, max_input_tokens, device)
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
                new_tokens = out[0][in_len:]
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
                try:
                    with gen_lock, torch.no_grad():
                        model.generate(**gen_kwargs)
                except Exception as exc:
                    sys.stderr.write(f"Generation error: {exc}\n")
                    sys.stderr.flush()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            threading.Thread(target=_generate, daemon=True).start()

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
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._send_json(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-gpu-mib", type=int, default=0)
    parser.add_argument("--max-cpu-mib", type=int, default=0)
    parser.add_argument("--max-ctx", type=int, default=4096)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    load_hf_model(
        args.model,
        args.max_gpu_mib,
        args.max_cpu_mib,
        args.max_ctx,
        load_in_4bit=args.load_in_4bit,
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
