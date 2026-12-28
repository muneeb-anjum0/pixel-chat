#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=== PixelChat Setup ==="
if [ ! -d ".venv" ]; then
  echo "Creating .venv..."
  python3 -m venv .venv
fi

source .venv/bin/activate
echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing .safetensors dependencies..."
pip install -r requirements.txt

echo ""
echo "Checking runtimes:"
command -v llama-server >/dev/null && echo "  [OK] llama-server found" || echo "  [--] llama-server not found (optional if Docker is installed)"
command -v docker >/dev/null && echo "  [OK] docker found" || echo "  [--] docker not found"
command -v nvidia-smi >/dev/null && echo "  [OK] NVIDIA GPU detected" || echo "  [--] No NVIDIA GPU detected (CPU mode)"

echo ""
echo "Done! Run ./start.sh to launch PixelChat."
