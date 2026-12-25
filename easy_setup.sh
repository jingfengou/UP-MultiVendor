#!/usr/bin/env bash
set -euo pipefail
# Activate the vendor environment and install its Torch/TorchVision first.
python -m pip install 'setuptools>=64,<81' wheel ninja
python -m pip install -r requirements.txt -r requirements/export.txt
python -m pip install --no-deps -r requirements/yolo11.txt -r requirements/yolo26.txt
# Use the same platform selection as a regular installation.
python -m pip install --no-build-isolation --no-deps -e .
