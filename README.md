# PixelChat ✦ Local AI

Got tired of cloud AI providers rate-limiting me mid-thought, randomly nerfing answers, charging monthly for the privilege of waiting in a queue, and sending my prompts to someone else's server. So one late night I went *bing bong* and built my own local chat app with a cozy pixel UI.

No subscriptions. No API keys. No internet needed once your models are downloaded. Just your own hardware doing its thing.

## What It Does
- **Supports both `.gguf` and `.safetensors` models**
  - `.gguf` runs via `llama-server` (local binary or Docker CUDA container) — supports Vision (`mmproj*.gguf`) too.
  - `.safetensors` runs via a lightweight `transformers` backend (`transformers_server.py`).
- **Dynamic GPU / RAM / CPU Auto-Tuner** — checks your live free VRAM, RAM, and CPU threads, leaves safe headroom so your PC doesn't crash, offloads overflow layers to RAM, and scales context up to `32768` tokens.
- **Pixel Hardware & Docker Scanner (`⚙ HW`)** — manual-refresh popup showing live CPU %, RAM, GPU %, VRAM, Disk, Docker containers, and images so you know what's eating memory before loading a model.
- **Local chat history** stored right in your browser (`localStorage`).

## Problems I Ran Into (So You Don't Have To)
1. **"Why are only 2 of my 10 models showing up?"**
   Turns out `llama.cpp` only reads `.gguf` files, while half the models I grabbed from Hugging Face were `.safetensors`. Added a built-in `transformers` backend so both show up with `GGUF` / `HF` badges.
2. **My GPU either got barely used or instantly OOM-crashed.**
   Hardcoded context limits were cutting answers short even when I had gigabytes of VRAM sitting idle — and bigger models crashed the whole thing. Replaced it with a live VRAM/RAM/CPU auto-tuner that reserves lean headroom and balances GPU layers + output tokens dynamically.
3. **Flying blind before loading a model.**
   No idea if a random Docker container or browser tab was eating half my VRAM. Built the manual **`⚙ HW`** scanner so I can check before hitting Load.

## Quick Start

### 1. Clone the repo
```bash
git clone <your-repo-url>
cd PixelChat
```

### 2. Put your models in `model/`
Drop either:
- **`.gguf` folders** (with optional `mmproj*.gguf` for vision), or
- **Hugging Face `.safetensors` folders** (`config.json` + `*.safetensors` + tokenizer files)

### 3. Pick your runtime
- **For `.gguf` models:** Install `llama-server` on your `PATH`, **or** have Docker with NVIDIA GPU support installed (PixelChat auto-uses `ghcr.io/ggml-org/llama.cpp:server-cuda`).
- **For `.safetensors` models:** Create a venv and install the Python deps:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install torch transformers safetensors accelerate
  ```

### 4. Launch
```bash
./start.sh
```
This starts the backend and opens `http://127.0.0.1:3000` in your browser. Pick a model, hit **Load**, and chat.

---
*Made out of mild cloud-AI annoyance and a love for chunky pixel borders.*
