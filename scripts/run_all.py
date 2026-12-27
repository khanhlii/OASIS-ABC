"""
Điểm vào duy nhất (Mục 5.2): Sinh lại toàn bộ thư mục `results/` trực tiếp từ `src/`.
Đảm bảo Nguyên tắc 1 (Mục 4): Xoá cả thư mục Notebook thì kết quả vẫn sinh lại được 100%.

Cách chạy từ thư mục gốc dự án:
    python scripts/run_all.py --config config.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.experiments import run_all_experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="Chay lai toan bo thu nghiem OASIS_ABC tu src/.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Duong dan tuong doi toi tep cau hinh YAML (mac dinh: config.yaml).",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    summary = run_all_experiments(cfg, ROOT_DIR)
    print(
        f"Hoan tat toan bo thu nghiem tu src/ trong {summary['elapsed_s']:.2f}s. "
        f"Da ghi {summary['n_rows']} dong vao {summary['ket_qua_path']}.",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
