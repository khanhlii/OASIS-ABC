"""
Điểm vào duy nhất (Cách A): Thực thi tuần tự 2 notebook chính theo tham số từ `config.yaml`.
Cách chạy từ thư mục gốc dự án:
    python scripts/run_all.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent


def execute_notebook(nb_path: Path, config_path: Path) -> float:
    """Chạy tuần tự toàn bộ các cell code của một tệp .ipynb trong không gian tên sạch."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        (idx, "".join(cell.get("source", [])))
        for idx, cell in enumerate(nb["cells"])
        if cell.get("cell_type") == "code" and "".join(cell.get("source", [])).strip()
    ]

    old_cwd = Path.cwd()
    old_cfg = os.environ.get("OASIS_CONFIG_PATH")
    old_mpl = os.environ.get("MPLBACKEND")

    os.environ["OASIS_CONFIG_PATH"] = str(config_path)
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(nb_path.parent)

    t0 = time.perf_counter()
    ns: dict = {"__name__": "__main__", "__file__": str(nb_path)}
    try:
        total = len(code_cells)
        for step, (cell_idx, code) in enumerate(code_cells, 1):
            print(f"  -> {nb_path.name} cell [{cell_idx}] ({step}/{total})...", flush=True)
            compiled = compile(code, f"{nb_path.name}#cell_{cell_idx}", "exec")
            exec(compiled, ns, ns)
    finally:
        os.chdir(old_cwd)
        if old_cfg is None:
            os.environ.pop("OASIS_CONFIG_PATH", None)
        else:
            os.environ["OASIS_CONFIG_PATH"] = old_cfg
        if old_mpl is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = old_mpl

    return time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chay 2 notebook chinh OASIS.ipynb va ABC_cai_tien.ipynb.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Duong dan toi tep cau hinh YAML (mac dinh: config.yaml).",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path
    cfg_path = cfg_path.resolve()

    notebooks = [
        ROOT_DIR / "Notebook" / "OASIS.ipynb",
        ROOT_DIR / "Notebook" / "ABC_cai_tien.ipynb",
    ]
    t_all = time.perf_counter()
    for nb_path in notebooks:
        print(f"=== Dang chay {nb_path.relative_to(ROOT_DIR)} voi config={cfg_path.name} ===", flush=True)
        dt = execute_notebook(nb_path, cfg_path)
        print(f"=== Hoan tat {nb_path.name} trong {dt:.2f}s ===\n", flush=True)

    total_s = time.perf_counter() - t_all
    res_dir = ROOT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "run_log.txt").write_text(f"Total runtime (s): {total_s:.2f}\n", encoding="utf-8")
    print(f"Hoan tat toan bo 2 notebook trong {total_s:.2f}s.", flush=True)
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
