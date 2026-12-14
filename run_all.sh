#!/usr/bin/env bash
# full pipeline (~1.5 h on an RTX 4060 Laptop; CNN CV is most of it)
set -euo pipefail
cd "$(dirname "$0")/scripts"
python prepare_data.py
python baselines_pca.py
python baseline_cnn.py
python dinov2_probe.py
python failure_modes.py
python make_figures.py
python ../report/make_card.py
