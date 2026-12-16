#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Updating system packages on Ubuntu 24.04 EC2 ==="
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git

echo "=== [2/4] Creating Python virtual environment ==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "=== [3/4] Installing lightweight CPU-only PyTorch ==="
pip install --index-url https://download.pytorch.org/whl/cpu torch

echo "=== [4/4] Installing project dependencies ==="
pip install -r requirements.txt

echo "=== Setup complete! Activate with: source .venv/bin/activate ==="
