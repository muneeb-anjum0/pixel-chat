#!/usr/bin/env python3
"""
PixelChat local backend:
- Scans /home/muneebanjum/Model for .gguf models (pairs sibling mmproj*.gguf)
- Serves the pixelated white-theme UI on http://127.0.0.1:3000
- Starts/switches llama-server (local binary or Docker CUDA container)
- Proxies OpenAI-compatible /v1/chat/completions with SSE streaming
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_ROOT = BASE_DIR / "model"
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8080
UI_PORT = 3000
DOCKER_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"
CONTAINER_NAME = "pixelchat-llama"

state_lock = threading.Lock()
llama_proc = None
active_model_id = None
active_vision = False
active_ctx_size = 4096
active_plan_note = ""
status_text = "offline"  # offline | starting | online | error
stage_text = ""
last_error = ""
runtime_mode = None  # "binary" | "docker" | None


def detect_runtime():
    if shutil.which("llama-server"):
        return "binary"
    if shutil.which("docker"):
        return "docker"
    return None


def scan_models():
    models = []
    if not MODELS_ROOT.exists():
        return models
    seen_hf_dirs = set()
    for root, dirs, files in os.walk(MODELS_ROOT):
        root_path = Path(root)
        # Skip PixelChat and hidden cache folders
        dirs[:] = [d for d in sorted(dirs) if d != "PixelChat" and not d.startswith(".")]
        files_lower = {f.lower(): f for f in files}

        # 1) GGUF models
        ggufs = sorted([f for f in files if f.lower().endswith(".gguf")])
        if ggufs:
            mmprojs = [f for f in ggufs if "mmproj" in f.lower()]
            weights = [f for f in ggufs if "mmproj" not in f.lower()]
            for w in weights:
                w_path = root_path / w
                rel_folder = root_path.relative_to(MODELS_ROOT)
                display_name = root_path.name if str(rel_folder) != "." else w
                mmproj_path = str(root_path / mmprojs[0]) if mmprojs else None
                size_gb = round(w_path.stat().st_size / (1024 ** 3), 2)
                models.append({
                    "id": str(w_path),
                    "name": display_name,
                    "file": w,
                    "path": str(w_path),
                    "format": "gguf",
                    "size_gb": size_gb,
                    "has_vision": mmproj_path is not None,
                    "mmproj_path": mmproj_path,
                })

        # 2) Hugging Face safetensors folders (config.json + *.safetensors)
        safetensors_files = sorted([f for f in files if f.lower().endswith(".safetensors")])
        if "config.json" in files_lower and safetensors_files and str(root_path) not in seen_hf_dirs:
            seen_hf_dirs.add(str(root_path))
            total_bytes = sum((root_path / f).stat().st_size for f in safetensors_files)
            size_gb = round(total_bytes / (1024 ** 3), 2)
            rel_folder = root_path.relative_to(MODELS_ROOT)
            display_name = root_path.name if str(rel_folder) != "." else safetensors_files[0]
            models.append({
                "id": str(root_path),
                "name": display_name,
                "file": f"{len(safetensors_files)} shard(s)",
                "path": str(root_path),
                "format": "safetensors",
                "size_gb": size_gb,
                "has_vision": False,
                "mmproj_path": None,
            })

    # Enrich models with GPU capacity fit + Tier ranking (FAST / MED / SLOW)
    # Use TOTAL GPU VRAM (not temporarily-occupied free VRAM) so ranking stays accurate while a model is loaded!
    total_vram_gb = 8.0
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=2,
            ).decode().strip().splitlines()[0]
            total_vram_gb = max(1.0, int(out.strip()) / 1024.0)
        except Exception:
            pass

    def _infer_best_for(name: str, has_vision: bool) -> str:
        low = name.lower()
        if "coder" in low:
            return "Coding & debugging"
        if has_vision or "gemma-3" in low or "gemma-4" in low or "qwen3.5" in low:
            return "Vision & general chat"
        if "1.5b" in low or "2b" in low:
            return "Ultra-fast quick replies"
        if "3b" in low or "mini" in low:
            return "Fast everyday chat"
        return "Balanced reasoning & chat"

    for m in models:
        size = m["size_gb"]
        is_gguf = m["format"] == "gguf"
        fits_gpu = size <= (total_vram_gb * 0.88)
        if fits_gpu:
            m["fit_label"] = "FULL GPU"
        elif size <= (total_vram_gb * 1.25):
            m["fit_label"] = "PARTIAL GPU"
        else:
            m["fit_label"] = "RAM OFFLOAD"

        # Quantized GGUF on CUDA is ~3x faster than unquantized 16-bit safetensors
        score = size * (0.45 if is_gguf else 1.0)
        if not fits_gpu:
            score += 6.0
        m["_score"] = score

        if is_gguf and fits_gpu:
            m["tier"] = "FAST"
        elif fits_gpu and size <= 6.2:
            m["tier"] = "MED"
        elif fits_gpu:
            m["tier"] = "HEAVY"
        else:
            m["tier"] = "SLOW"
        m["speed_label"] = m["tier"]

        m["best_for"] = _infer_best_for(m["name"], m["has_vision"])
        if not is_gguf and not fits_gpu:
            m["tip"] = "Enable 4-bit (bitsandbytes) or grab a Q4 GGUF for huge speedups."
        elif is_gguf and fits_gpu:
            m["tip"] = "Fits cleanly on GPU via quantized llama.cpp — best speed & quality!"
        elif fits_gpu:
            m["tip"] = "Fits in VRAM, but slower than GGUF because it's unquantized 16-bit."
        else:
            m["tip"] = "Exceeds VRAM and spills into RAM; expect slower token generation."

    models.sort(key=lambda m: (0 if m["tier"] == "FAST" else 1 if m["tier"] == "MED" else 2 if m["tier"] == "HEAVY" else 3, m["_score"], m["size_gb"], m["name"].lower()))
    for m in models:
        m.pop("_score", None)
    return models


def stop_llama():
    global llama_proc, status_text, active_model_id
    if llama_proc is not None:
        try:
            llama_proc.terminate()
            llama_proc.wait(timeout=5)
        except Exception:
            try:
                llama_proc.kill()
            except Exception:
                pass
        llama_proc = None
    if shutil.which("docker"):
        subprocess.run(
            ["docker", "rm", "-f", CONTAINER_NAME],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    active_model_id = None
    status_text = "offline"


def wait_for_llama(timeout=120):
    deadline = time.time() + timeout
    url = f"http://{LLAMA_HOST}:{LLAMA_PORT}/health"
    while time.time() < deadline:
        with state_lock:
            if status_text != "starting":
                return False
            proc = llama_proc
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.6)
    return False


def pick_smart_ctx(model, use_vision):
    """Query live GPU VRAM, system RAM, and CPU threads to build a safe dynamic resource plan."""
    free_mib = None
    total_mib = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=3,
            ).decode().strip().splitlines()[0]
            f_s, t_s = [x.strip() for x in out.split(",")]
            free_mib = int(f_s)
            total_mib = int(t_s)
        except Exception:
            pass

    avail_ram_mib = 4096
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_ram_mib = int(line.split()[1]) // 1024
                    break
    except Exception:
        pass

    cpu_count = os.cpu_count() or 4
    threads = max(2, cpu_count - 2)

    if free_mib is None:
        ctx = 8192 if avail_ram_mib >= 10000 else (4096 if avail_ram_mib >= 5000 else 2048)
        return {
            "ctx_size": ctx,
            "n_gpu_layers": 0,
            "threads": threads,
            "max_gpu_mib": 0,
            "max_cpu_mib": max(1024, int(avail_ram_mib * 0.75)),
            "note": f"CPU mode ({threads}T) → ctx {ctx}, RAM cap {int(avail_ram_mib * 0.75)} MiB",
        }

    # Reserve a lean safety headroom so the GPU is well-utilized without crashing the OS/driver
    vram_reserve_mib = max(512, int((total_mib or free_mib) * 0.08))
    safe_gpu_mib = max(512, free_mib - vram_reserve_mib)
    safe_cpu_mib = max(1024, int(avail_ram_mib * 0.85))

    model_mib = model["size_gb"] * 1024
    mm_mib = 0
    if use_vision and model.get("mmproj_path"):
        try:
            mm_mib = Path(model["mmproj_path"]).stat().st_size / (1024 * 1024)
        except Exception:
            mm_mib = 700

    kv_headroom = safe_gpu_mib - model_mib - mm_mib
    if kv_headroom >= 4500:
        ctx = 32768
        ngl = 99
    elif kv_headroom >= 2800:
        ctx = 16384
        ngl = 99
    elif kv_headroom >= 1200:
        ctx = 8192
        ngl = 99
    elif kv_headroom >= 500:
        ctx = 4096
        ngl = 99
    else:
        # Model exceeds safe VRAM: dynamically offload proportional layers to GPU, rest to RAM
        ctx = 8192 if avail_ram_mib >= 8000 else (4096 if avail_ram_mib >= 5000 else 2048)
        fit_ratio = max(0.0, min(1.0, (safe_gpu_mib - mm_mib - 384) / max(1.0, model_mib)))
        ngl = max(0, int(fit_ratio * 32))

    note = (
        f"GPU {safe_gpu_mib}/{free_mib} MiB safe · RAM {safe_cpu_mib} MiB · "
        f"ctx {ctx} · ngl {ngl} · {threads}T"
    )
    return {
        "ctx_size": ctx,
        "n_gpu_layers": ngl,
        "threads": threads,
        "max_gpu_mib": safe_gpu_mib,
        "max_cpu_mib": safe_cpu_mib,
        "note": note,
    }


def read_cpu_percent():
    try:
        def _snap():
            with open("/proc/stat") as f:
                parts = f.readline().split()
            vals = [int(x) for x in parts[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return idle, total
        i1, t1 = _snap()
        time.sleep(0.12)
        i2, t2 = _snap()
        dt = t2 - t1
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, (1.0 - (i2 - i1) / dt) * 100.0)), 1)
    except Exception:
        return None


def collect_hardware_snapshot():
    snap = {
        "timestamp": time.strftime("%H:%M:%S"),
        "cpu": {"name": "Unknown", "threads": os.cpu_count() or 0, "usage_pct": None},
        "ram": {"used_gib": 0, "total_gib": 0, "free_gib": 0, "usage_pct": 0},
        "gpu": {"available": False, "name": "None / CPU", "usage_pct": None, "vram_used_gib": 0, "vram_total_gib": 0, "vram_free_gib": 0, "vram_pct": 0, "temp_c": None},
        "disk": {"used_gib": 0, "total_gib": 0, "free_gib": 0, "usage_pct": 0},
        "docker": {"available": False, "error": "", "containers": [], "images": []},
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    snap["cpu"]["name"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    snap["cpu"]["usage_pct"] = read_cpu_percent()

    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
        total_k = mem.get("MemTotal", 0)
        avail_k = mem.get("MemAvailable", 0)
        used_k = max(0, total_k - avail_k)
        snap["ram"] = {
            "used_gib": round(used_k / (1024 * 1024), 2),
            "total_gib": round(total_k / (1024 * 1024), 2),
            "free_gib": round(avail_k / (1024 * 1024), 2),
            "usage_pct": round((used_k / total_k) * 100.0, 1) if total_k else 0,
        }
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL, timeout=4,
            ).decode().strip().splitlines()[0]
            name, util, used_m, total_m, free_m, temp_c = [x.strip() for x in out.split(",")]
            used_i, total_i, free_i = int(used_m), int(total_m), int(free_m)
            snap["gpu"] = {
                "available": True,
                "name": name.replace("NVIDIA GeForce ", ""),
                "usage_pct": int(util) if util.isdigit() else None,
                "vram_used_gib": round(used_i / 1024, 2),
                "vram_total_gib": round(total_i / 1024, 2),
                "vram_free_gib": round(free_i / 1024, 2),
                "vram_pct": round((used_i / total_i) * 100.0, 1) if total_i else 0,
                "temp_c": int(temp_c) if temp_c.isdigit() else None,
                "processes": [],
            }
            try:
                pout = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=3,
                ).decode().strip()
                procs = []
                for line in pout.splitlines():
                    if not line.strip():
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        procs.append({"pid": parts[0], "name": parts[1], "mem_mib": parts[2]})
                snap["gpu"]["processes"] = procs
            except Exception:
                pass
        except Exception:
            pass

    try:
        usage = shutil.disk_usage(str(MODELS_ROOT if MODELS_ROOT.exists() else BASE_DIR))
        snap["disk"] = {
            "used_gib": round(usage.used / (1024 ** 3), 1),
            "total_gib": round(usage.total / (1024 ** 3), 1),
            "free_gib": round(usage.free / (1024 ** 3), 1),
            "usage_pct": round((usage.used / usage.total) * 100.0, 1) if usage.total else 0,
        }
    except Exception:
        pass

    if shutil.which("docker"):
        try:
            ps_out = subprocess.check_output(
                ["docker", "ps", "-a", "--format", "{{json .}}"],
                stderr=subprocess.PIPE, timeout=6,
            ).decode("utf-8", errors="replace").strip()
            snap["docker"]["available"] = True

            stats_map = {}
            try:
                st_out = subprocess.check_output(
                    ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                    stderr=subprocess.DEVNULL, timeout=8,
                ).decode("utf-8", errors="replace").strip()
                for line in st_out.splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    stats_map[obj.get("Name", "")] = obj
            except Exception:
                pass

            containers = []
            for line in ps_out.splitlines():
                if not line.strip():
                    continue
                c = json.loads(line)
                cname = c.get("Names", "")
                st = stats_map.get(cname, {})
                containers.append({
                    "id": c.get("ID", ""),
                    "name": cname,
                    "image": c.get("Image", ""),
                    "state": c.get("State", ""),
                    "status": c.get("Status", ""),
                    "ports": c.get("Ports", ""),
                    "cpu_pct": st.get("CPUPerc", "-"),
                    "mem_usage": st.get("MemUsage", "-"),
                    "mem_pct": st.get("MemPerc", "-"),
                })
            snap["docker"]["containers"] = containers

            img_out = subprocess.check_output(
                ["docker", "images", "--format", "{{json .}}"],
                stderr=subprocess.DEVNULL, timeout=6,
            ).decode("utf-8", errors="replace").strip()
            images = []
            for line in img_out.splitlines():
                if not line.strip():
                    continue
                im = json.loads(line)
                images.append({
                    "id": im.get("ID", ""),
                    "repo": im.get("Repository", ""),
                    "tag": im.get("Tag", ""),
                    "size": im.get("Size", ""),
                    "created": im.get("CreatedSince", ""),
                })
            snap["docker"]["images"] = images
        except subprocess.CalledProcessError as e:
            err = (e.stderr or b"").decode("utf-8", errors="replace").strip()
            snap["docker"]["error"] = err or "Docker daemon not reachable"
        except Exception as e:
            snap["docker"]["error"] = str(e)
    else:
        snap["docker"]["error"] = "docker CLI not found on PATH"

    return snap


def launch_model(model, use_vision, ctx_size=8192, use_4bit=False):
    global llama_proc, active_model_id, active_vision, status_text, stage_text, last_error, runtime_mode, active_plan_note
    is_hf = model.get("format") == "safetensors"
    if is_hf:
        runtime_mode = "transformers"
    else:
        runtime_mode = detect_runtime()
        if runtime_mode is None:
            with state_lock:
                status_text = "error"
                stage_text = ""
                last_error = "Neither `llama-server` nor `docker` was found on PATH."
            return

    plan = pick_smart_ctx(model, use_vision)
    smart_ctx = plan["ctx_size"]
    vram_note = plan["note"] + (" · 4-bit" if (is_hf and use_4bit) else "")
    with state_lock:
        stop_llama()
        status_text = "starting"
        stage_text = f"Auto-Tuner: {vram_note}"
        active_model_id = model["id"]
        active_vision = bool(use_vision and model["has_vision"])
        global active_ctx_size
        active_ctx_size = smart_ctx
        active_plan_note = vram_note
        last_error = ""

    recent_stderr = []

    def _tail_stderr(proc):
        global stage_text
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                recent_stderr.append(line)
                if len(recent_stderr) > 30:
                    recent_stderr.pop(0)
                low = line.lower()
                if "pulling" in low or "downloading" in low or "extracting" in low or "unable to find image" in low:
                    stage_text = line[:90]
                elif "loading model" in low or "loading tokenizer" in low or "load_tensors" in low or "clip" in low:
                    stage_text = line[:90]
                elif "http server listening" in low or "starting the main loop" in low:
                    stage_text = "Server ready, running health check..."
        except Exception:
            pass

    def _runner():
        global llama_proc, status_text, stage_text, last_error
        try:
            if runtime_mode == "transformers":
                stage_text = f"Starting transformers server ({model['name']})..."
                cmd = [
                    sys.executable,
                    str(BASE_DIR / "transformers_server.py"),
                    "--model", model["path"],
                    "--host", LLAMA_HOST,
                    "--port", str(LLAMA_PORT),
                    "--max-gpu-mib", str(plan["max_gpu_mib"]),
                    "--max-cpu-mib", str(plan["max_cpu_mib"]),
                    "--max-ctx", str(smart_ctx),
                ]
                if use_4bit:
                    cmd.append("--load-in-4bit")
                llama_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            elif runtime_mode == "binary":
                stage_text = f"Starting llama-server ({model['file']})..."
                cmd = [
                    "llama-server",
                    "-m", model["path"],
                    "--host", LLAMA_HOST,
                    "--port", str(LLAMA_PORT),
                    "-c", str(smart_ctx),
                    "-ngl", str(plan["n_gpu_layers"]),
                    "-t", str(plan["threads"]),
                ]
                if active_vision and model["mmproj_path"]:
                    cmd += ["--mmproj", model["mmproj_path"]]
                llama_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            else:
                img_check = subprocess.run(
                    ["docker", "image", "inspect", DOCKER_IMAGE],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if img_check.returncode != 0:
                    stage_text = f"Pulling Docker image: {DOCKER_IMAGE}..."
                else:
                    stage_text = f"Starting container ({model['file']})..."
                rel_model = Path(model["path"]).relative_to(MODELS_ROOT)
                cmd = [
                    "docker", "run", "--rm", "--name", CONTAINER_NAME,
                    "--gpus", "all",
                    "-p", f"{LLAMA_HOST}:{LLAMA_PORT}:8080",
                    "-v", f"{MODELS_ROOT}:/models:ro",
                    DOCKER_IMAGE,
                    "-m", f"/models/{rel_model}",
                    "--host", "0.0.0.0",
                    "--port", "8080",
                    "-c", str(smart_ctx),
                    "-ngl", str(plan["n_gpu_layers"]),
                    "-t", str(plan["threads"]),
                ]
                if active_vision and model["mmproj_path"]:
                    rel_mm = Path(model["mmproj_path"]).relative_to(MODELS_ROOT)
                    cmd += ["--mmproj", f"/models/{rel_mm}"]
                llama_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )

            threading.Thread(target=_tail_stderr, args=(llama_proc,), daemon=True).start()
            ok = wait_for_llama(timeout=180)
            with state_lock:
                if ok:
                    status_text = "online"
                    stage_text = ""
                else:
                    if llama_proc and llama_proc.poll() is not None:
                        err = "\n".join(recent_stderr[-6:]).strip()
                        last_error = err[-600:] if err else "llama-server exited unexpectedly."
                    else:
                        last_error = f"Timed out while: {stage_text}"
                    status_text = "error"
                    stage_text = ""
        except Exception as exc:
            with state_lock:
                status_text = "error"
                stage_text = ""
                last_error = str(exc)

    threading.Thread(target=_runner, daemon=True).start()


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
        if self.path == "/" or self.path == "/index.html":
            html = (BASE_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/models":
            models = scan_models()
            with state_lock:
                self._send_json(200, {
                    "models": models,
                    "active_model_id": active_model_id,
                    "active_vision": active_vision,
                    "status": status_text,
                    "error": last_error,
                    "runtime": detect_runtime(),
                    "models_root": str(MODELS_ROOT),
                })
            return

        if self.path == "/api/status":
            with state_lock:
                self._send_json(200, {
                    "active_model_id": active_model_id,
                    "active_vision": active_vision,
                    "status": status_text,
                    "stage": stage_text,
                    "error": last_error,
                    "runtime": runtime_mode or detect_runtime(),
                    "ctx_size": active_ctx_size,
                    "plan_note": active_plan_note,
                })
            return

        if self.path == "/api/hardware":
            self._send_json(200, collect_hardware_snapshot())
            return

        if self.path == "/api/specs":
            specs = {"cpu": "Unknown", "ram": "Unknown", "gpu": "None / CPU", "vram": "-", "disk": "Unknown"}
            try:
                with open("/proc/cpuinfo") as f:
                    for line in f:
                        if "model name" in line:
                            specs["cpu"] = line.split(":", 1)[1].strip()
                            break
                specs["cpu"] += f" ({os.cpu_count() or '?'} threads)"
            except Exception:
                pass
            try:
                mem = {}
                with open("/proc/meminfo") as f:
                    for line in f:
                        k, v = line.split(":", 1)
                        mem[k.strip()] = int(v.strip().split()[0])
                total_g = round(mem["MemTotal"] / (1024 * 1024), 1)
                avail_g = round(mem.get("MemAvailable", 0) / (1024 * 1024), 1)
                specs["ram"] = f"{avail_g} / {total_g} GiB free"
            except Exception:
                pass
            if shutil.which("nvidia-smi"):
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                        stderr=subprocess.DEVNULL, timeout=3,
                    ).decode().strip().splitlines()[0]
                    name, total_m, free_m = [x.strip() for x in out.split(",")]
                    specs["gpu"] = name.replace("NVIDIA GeForce ", "")
                    specs["vram"] = f"{round(int(free_m)/1024, 1)} / {round(int(total_m)/1024, 1)} GiB free"
                except Exception:
                    pass
            try:
                usage = shutil.disk_usage(str(MODELS_ROOT if MODELS_ROOT.exists() else BASE_DIR))
                specs["disk"] = f"{round(usage.free / (1024**3), 1)} / {round(usage.total / (1024**3), 1)} GiB free"
            except Exception:
                pass
            self._send_json(200, specs)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if self.path == "/api/load":
            model_id = payload.get("model_id")
            use_vision = bool(payload.get("vision", False))
            use_4bit = bool(payload.get("load_in_4bit", False))
            ctx_size = int(payload.get("ctx_size", 8192))
            models = scan_models()
            match = next((m for m in models if m["id"] == model_id), None)
            if not match:
                self._send_json(404, {"error": "Model not found"})
                return
            launch_model(match, use_vision, ctx_size=ctx_size, use_4bit=use_4bit)
            self._send_json(200, {"ok": True, "status": "starting"})
            return

        if self.path == "/api/docker/action":
            action = str(payload.get("action", "")).lower()
            target = str(payload.get("target", "")).strip()
            if action not in ("stop", "rm", "rmi") or not target:
                self._send_json(400, {"error": "Invalid docker action or target"})
                return
            if "ghcr.io/ggml-org/llama.cpp:server-cuda" in target or target == "e9f4ea45636b":
                self._send_json(403, {"error": "Cannot remove critical PixelChat image"})
                return
            if not shutil.which("docker"):
                self._send_json(500, {"error": "docker CLI not found"})
                return
            if action == "stop":
                cmd = ["docker", "stop", target]
            elif action == "rm":
                cmd = ["docker", "rm", "-f", target]
            else:
                cmd = ["docker", "rmi", "-f", target]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if res.returncode != 0:
                self._send_json(500, {"error": (res.stderr or res.stdout or "Docker action failed").strip()})
                return
            self._send_json(200, {"ok": True, "action": action, "target": target})
            return

        if self.path == "/api/gpu/kill":
            try:
                pid = int(payload.get("pid", 0))
            except Exception:
                self._send_json(400, {"error": "Invalid PID"})
                return
            if pid <= 1 or pid == os.getpid():
                self._send_json(403, {"error": "Cannot stop critical process"})
                return
            try:
                os.kill(pid, signal.SIGTERM)
                time.sleep(0.3)
                try:
                    os.kill(pid, 0)
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._send_json(200, {"ok": True, "pid": pid})
            except ProcessLookupError:
                self._send_json(200, {"ok": True, "pid": pid})
            except PermissionError:
                self._send_json(403, {"error": f"Permission denied stopping PID {pid}"})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if self.path == "/api/stop":
            with state_lock:
                stop_llama()
            self._send_json(200, {"ok": True, "status": "offline"})
            return

        if self.path == "/api/agent/tool":
            tool = str(payload.get("tool", ""))
            args = payload.get("args") or {}
            raw_ws = str(payload.get("workspace") or "").strip()
            workspace = Path(raw_ws).expanduser().resolve() if raw_ws else BASE_DIR.resolve()
            if not workspace.exists():
                self._send_json(400, {"error": f"Workspace folder does not exist: {workspace}"})
                return
            if not workspace.is_dir():
                self._send_json(400, {"error": f"Workspace is not a directory: {workspace}"})
                return

            def _safe_path(rel):
                p = (workspace / str(rel or ".")).resolve()
                if not str(p).startswith(str(workspace)):
                    raise ValueError("Path escapes workspace directory")
                return p

            try:
                if tool == "list_files":
                    p = _safe_path(args.get("path", "."))
                    entries = []
                    for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                        if item.name in (".git", "node_modules", "__pycache__", ".venv", "model"):
                            continue
                        entries.append(item.name + ("/" if item.is_dir() else ""))
                    self._send_json(200, {"ok": True, "result": "\n".join(entries[:200]) or "(empty)"})
                elif tool == "read_file":
                    p = _safe_path(args.get("path", ""))
                    if not p.is_file():
                        self._send_json(404, {"error": f"File not found: {p.name}"})
                        return
                    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                    s = max(1, int(args.get("start_line") or 1))
                    e = min(len(lines), int(args.get("end_line") or min(len(lines), s + 200)))
                    out = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
                    self._send_json(200, {"ok": True, "result": out[:12000]})
                elif tool == "write_file":
                    rel = str(args.get("path", "")).strip()
                    if not rel:
                        self._send_json(400, {"error": "Missing file path"})
                        return
                    p = _safe_path(rel)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    content = str(args.get("content", ""))
                    p.write_text(content, encoding="utf-8")
                    self._send_json(200, {
                        "ok": True,
                        "path": str(p),
                        "result": f"Wrote {p.relative_to(workspace)} ({len(content)} bytes)",
                    })
                elif tool == "edit_file":
                    p = _safe_path(args.get("path", ""))
                    txt = p.read_text(encoding="utf-8")
                    tgt = str(args.get("target", ""))
                    rep = str(args.get("replacement", ""))
                    if not tgt or tgt not in txt:
                        self._send_json(400, {"error": "Target text not found in file"})
                        return
                    p.write_text(txt.replace(tgt, rep, 1), encoding="utf-8")
                    self._send_json(200, {"ok": True, "result": f"Edited {p.relative_to(workspace)}"})
                elif tool == "search_text":
                    q = str(args.get("query", "")).strip()
                    if not q:
                        self._send_json(400, {"error": "Empty query"})
                        return
                    res = subprocess.run(
                        ["grep", "-rnI", "--exclude-dir=.git", "--exclude-dir=node_modules", "--exclude-dir=model", "--exclude-dir=.venv", q, str(workspace)],
                        capture_output=True, text=True, timeout=8,
                    )
                    self._send_json(200, {"ok": True, "result": (res.stdout or "No matches")[:8000]})
                elif tool == "run_command":
                    cmd = str(args.get("command", "")).strip()
                    if not cmd:
                        self._send_json(400, {"error": "Empty command"})
                        return
                    res = subprocess.run(cmd, shell=True, cwd=str(workspace), capture_output=True, text=True, timeout=30)
                    out = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
                    self._send_json(200, {"ok": res.returncode == 0, "exit_code": res.returncode, "result": out[:10000] or f"(exit {res.returncode})"})
                else:
                    self._send_json(400, {"error": f"Unknown tool: {tool}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/chat":
            # Auto-manage input/output tokens so we never overflow active_ctx_size
            msgs = list(payload.get("messages", []))
            if not msgs or msgs[0].get("role") != "system":
                msgs.insert(0, {
                    "role": "system",
                    "content": "Be concise, direct, and stay strictly on topic. Answer the question plainly without unnecessary filler or rambling.",
                })
            if "temperature" not in payload:
                payload["temperature"] = 0.35
            # Disable hidden chain-of-thought essays on thinking models (e.g. Qwen3.5) for instant replies
            if "chat_template_kwargs" not in payload:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            def _est_tokens(m):
                c = m.get("content", "")
                if isinstance(c, str):
                    return max(4, len(c) // 4 + 4)
                total = 4
                for part in c:
                    if part.get("type") == "text":
                        total += len(part.get("text", "")) // 4
                    elif part.get("type") == "image_url":
                        total += 512  # rough estimate for image tokens
                return total

            with state_lock:
                ctx_budget = active_ctx_size or 8192
            # Always reserve generous output room (at least 40% of context, capped at 4096)
            reserve_out = min(4096, max(1024, int(ctx_budget * 0.4)))
            max_input = max(512, ctx_budget - reserve_out)
            trimmed = []
            used = 0
            for m in reversed(msgs):
                t = _est_tokens(m)
                if trimmed and used + t > max_input:
                    break
                trimmed.append(m)
                used += t
            trimmed.reverse()
            payload["messages"] = trimmed
            if "max_tokens" not in payload or not payload["max_tokens"]:
                remaining = max(reserve_out, ctx_budget - used - 64)
                payload["max_tokens"] = max(512, min(remaining, ctx_budget - 64))

            req_body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"http://{LLAMA_HOST}:{LLAMA_PORT}/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=300)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                self._send_json(e.code, {"error": detail or str(e)})
            except Exception as e:
                self._send_json(502, {"error": f"Model server not reachable: {e}"})
            return

        self._send_json(404, {"error": "Not found"})


def main():
    def _shutdown(*_):
        with state_lock:
            stop_llama()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    server = ThreadingHTTPServer(("127.0.0.1", UI_PORT), Handler)
    print(f"PixelChat running at http://127.0.0.1:{UI_PORT}")
    print(f"Scanning models in: {MODELS_ROOT}")
    print(f"Detected runtime:   {detect_runtime() or 'none'}")
    server.serve_forever()


if __name__ == "__main__":
    main()
