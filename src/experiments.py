"""
Tầng điều phối thực nghiệm độc lập trong src/ cho đồ án OASIS_ABC.
Đáp ứng Nguyên tắc 1 (Mục 4): Toàn bộ hàm sinh dữ liệu, chạy thí nghiệm, đo sai số,
hồi quy Big-O và vẽ biểu đồ đều nằm trong src/ — xóa Notebook vẫn chạy lại được 100%.
"""

from __future__ import annotations

import csv
import io
import cProfile
import pstats
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import linregress, t as student_t, wasserstein_distance

from src.ABC import ABC
from src.OASIS import OASIS
from src.PURE_ABC import Pure_ABCRejection


plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 11})


def generate_hmm_observation(length: int, theta_true: float, gamma: float, seed: int) -> str:
    """Sinh chuỗi quan sát nhị phân 'A'/'B' độ dài L từ HMM 2 trạng thái đối xứng."""
    rng = np.random.default_rng(seed)
    switches = rng.random(length - 1) < theta_true
    hidden = np.concatenate(([0], np.cumsum(switches) % 2))
    obs_bits = (hidden + (rng.random(length) > gamma)) % 2
    return "".join("A" if int(bit) == 0 else "B" for bit in obs_bits)


def compute_exact_true_posterior(
    obs_str: str, gamma: float, bins: np.ndarray, grid_size: int = 2000
):
    """Tính True Posterior chính xác của mô hình HMM bằng thuật toán Forward (log-scaled)."""
    obs = np.array([0 if c == "A" else 1 for c in obs_str], dtype=np.uint8)
    L = len(obs)
    thetas = np.linspace(1e-5, 1.0 - 1e-5, grid_size)
    dx = thetas[1] - thetas[0]
    emit = np.array([[gamma, 1.0 - gamma], [1.0 - gamma, gamma]])
    log_liks = np.zeros_like(thetas)

    for idx, th in enumerate(thetas):
        trans = np.array([[1.0 - th, th], [th, 1.0 - th]])
        alpha = 0.5 * emit[:, obs[0]]
        log_scale = 0.0
        for t in range(1, L):
            alpha = (alpha @ trans) * emit[:, obs[t]]
            s = np.sum(alpha)
            if s > 0.0:
                alpha /= s
                log_scale += np.log(s)
        log_liks[idx] = log_scale + np.log(max(float(np.sum(alpha)), 1e-300))

    log_liks -= np.max(log_liks)
    likelihoods = np.exp(log_liks)
    post_density = likelihoods / (np.sum(likelihoods) * dx)

    bin_probs = np.zeros(len(bins) - 1, dtype=float)
    for i in range(len(bins) - 1):
        mask = (thetas >= bins[i]) & (
            thetas <= bins[i + 1] if i == len(bins) - 2 else thetas < bins[i + 1]
        )
        bin_probs[i] = float(np.sum(post_density[mask]) * dx)
    bin_probs /= np.sum(bin_probs)
    return thetas, post_density, bin_probs


def compute_abc_asymptotic_limit(
    obs_str: str,
    gamma: float,
    eps: float,
    bins: np.ndarray,
    n_ref: int = 1_000_000,
    seed: int = 999,
):
    """Xấp xỉ phân phối giới hạn Target ABC Rejection với `n_ref` mẫu chuẩn theo chunk."""
    obs = np.array([0 if c == "A" else 1 for c in obs_str], dtype=np.uint8)
    L = len(obs)
    s_obs = int(np.sum(obs[1:] != obs[:-1]))
    rng = np.random.default_rng(seed)
    total_hist = np.zeros(len(bins) - 1, dtype=float)
    total_acc = 0
    chunk = 100_000

    for done in range(0, n_ref, chunk):
        cur = min(chunk, n_ref - done)
        th = rng.uniform(0.0, 1.0, size=(cur, 1))
        init_state = rng.integers(0, 2, size=(cur, 1), dtype=np.uint8)
        switches = rng.random((cur, L - 1)) < th
        hidden = np.empty((cur, L), dtype=np.uint8)
        hidden[:, 0] = init_state[:, 0]
        hidden[:, 1:] = (init_state + np.cumsum(switches, axis=1)) & 1
        sim_data = hidden ^ (rng.random((cur, L)) > gamma).astype(np.uint8)
        s_sim = np.sum(sim_data[:, 1:] != sim_data[:, :-1], axis=1)
        accepted = th[np.abs(s_sim - s_obs) <= eps, 0]
        hist, _ = np.histogram(accepted, bins=bins)
        total_hist += hist
        total_acc += len(accepted)

    return total_hist / np.sum(total_hist), total_acc / n_ref


def compute_metrics(samples: np.ndarray, target_bin_probs: np.ndarray, bins: np.ndarray):
    """Tính TVD và Wasserstein-1 (W1) giữa tập mẫu ước lượng và phân phối đích."""
    s = np.asarray(samples, dtype=float).ravel()
    if len(s) == 0:
        return 1.0, 1.0
    hist, _ = np.histogram(s, bins=bins)
    total = float(np.sum(hist))
    if total <= 0.0:
        return 1.0, 1.0
    est_probs = hist / total
    tvd = 0.5 * float(np.sum(np.abs(est_probs - target_bin_probs)))
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    w1 = float(wasserstein_distance(bin_centers, bin_centers, est_probs, target_bin_probs))
    return tvd, w1


def summarize_with_ci(
    values: list[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Tính trung bình, độ lệch chuẩn mẫu, khoảng tin cậy Student-t và Bootstrap 95%."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    half_width = (
        float(student_t.ppf(0.5 + 0.5 * confidence, df=n - 1) * std / np.sqrt(n))
        if n > 1
        else 0.0
    )
    rng = np.random.default_rng(seed)
    boot_means = np.array([float(np.mean(arr[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    alpha = 1.0 - confidence
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "t_ci_low": mean - half_width,
        "t_ci_high": mean + half_width,
        "boot_ci_low": float(np.quantile(boot_means, 0.5 * alpha)),
        "boot_ci_high": float(np.quantile(boot_means, 1.0 - 0.5 * alpha)),
    }


def lv_rk4_single(
    params,
    u0: float = 50.0,
    v0: float = 50.0,
    p1: float = 1.0,
    p3: float = 1.0,
    T: float = 20.0,
    n_steps: int = 1000,
) -> float:
    """Tích phân hệ Lotka–Volterra bằng RK4 và trả về min u(t) trên [0, T]."""
    p2, p4 = float(params[0]), float(params[1])
    dt = T / n_steps
    half_dt = 0.5 * dt
    u, v = u0, v0
    min_u = u
    for _ in range(n_steps):
        k1u = u * (p1 - p2 * v)
        k1v = -v * (p3 - p4 * u)
        u2 = u + half_dt * k1u
        v2 = v + half_dt * k1v
        k2u = u2 * (p1 - p2 * v2)
        k2v = -v2 * (p3 - p4 * u2)
        u3 = u + half_dt * k2u
        v3 = v + half_dt * k2v
        k3u = u3 * (p1 - p2 * v3)
        k3v = -v3 * (p3 - p4 * u3)
        u4 = u + dt * k3u
        v4 = v + dt * k3v
        k4u = u4 * (p1 - p2 * v4)
        k4v = -v4 * (p3 - p4 * u4)
        u += (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        if u < min_u:
            min_u = u
    return min_u


def lv_rk4_batch(
    p2: np.ndarray,
    p4: np.ndarray,
    u0: float = 50.0,
    v0: float = 50.0,
    p1: float = 1.0,
    p3: float = 1.0,
    T: float = 20.0,
    n_steps: int = 1000,
) -> np.ndarray:
    """Phiên bản RK4 vector hóa tính Ground Truth trên lưới cho Lotka–Volterra."""
    dt = T / n_steps
    half_dt = 0.5 * dt
    u = np.full_like(p2, u0, dtype=float)
    v = np.full_like(p2, v0, dtype=float)
    min_u = u.copy()
    for _ in range(n_steps):
        k1u = u * (p1 - p2 * v)
        k1v = -v * (p3 - p4 * u)
        u2 = u + half_dt * k1u
        v2 = v + half_dt * k1v
        k2u = u2 * (p1 - p2 * v2)
        k2v = -v2 * (p3 - p4 * u2)
        u3 = u + half_dt * k2u
        v3 = v + half_dt * k2v
        k3u = u3 * (p1 - p2 * v3)
        k3v = -v3 * (p3 - p4 * u3)
        u4 = u + dt * k3u
        v4 = v + dt * k3v
        k4u = u4 * (p1 - p2 * v4)
        k4v = -v4 * (p3 - p4 * u4)
        u += (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        np.minimum(min_u, u, out=min_u)
    return min_u


def _analytic_2d_func(name: str):
    if name == "P_circle":
        return (lambda x: x[0] ** 2 + x[1] ** 2), (lambda X, Y: X ** 2 + Y ** 2)
    if name == "P_ring":
        return (lambda x: x[0] ** 2 + x[1] ** 2), (lambda X, Y: X ** 2 + Y ** 2)
    if name == "P_doughnut":
        return (lambda x: x[0] ** 2 + x[1] ** 2 + x[0] * x[1]), (lambda X, Y: X ** 2 + Y ** 2 + X * Y)
    raise ValueError(f"Unknown 2D example: {name}")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_oasis_benchmarks(cfg: dict[str, Any], results_dir: Path) -> list[dict[str, Any]]:
    """Chạy kiểm chứng OASIS trên 3 bài toán 2D Set Inversion và ODE Lotka–Volterra."""
    ob = cfg["oasis_benchmarks"]
    owner_oasis = cfg["project"]["thanh_vien"]["tv2"]
    rows_kq: list[dict[str, Any]] = []
    rows_detail: list[dict[str, Any]] = []
    panels: list[dict[str, Any]] = []

    res = int(ob.get("grid_resolution_2d", 250))
    g = np.linspace(-3.0, 3.0, res)
    X, Y = np.meshgrid(g, g)
    grid = np.column_stack([X.ravel(), Y.ravel()])

    for ex in ob["examples_2d"]:
        name = ex["name"]
        f_scalar, f_grid = _analytic_2d_func(name)
        Fv = f_grid(X, Y)
        lo, hi = float(ex["low_out"][0]), float(ex["high_out"][0])

        model = OASIS(
            input_dim=2,
            F=f_scalar,
            low_in=ex["low_in"],
            high_in=ex["high_in"],
            low_out=ex["low_out"],
            high_out=ex["high_out"],
            C=float(ob["C"]),
            gamma=ob["gamma"],
            seed=int(ex["seed"]),
        )
        model.active_learning(
            len_of_initial_sample=int(ex["n_init"]),
            len_of_final_sample=int(ex["n_final"]),
        )
        pred = model.predict(grid).reshape(X.shape) == 1
        truth = (Fv >= lo) & (Fv <= hi)
        iou = float((pred & truth).sum() / (pred | truth).sum())
        acc = float(model.evaluate(n_test=int(ob["eval_test_samples"]), seed=int(ob["eval_seed"])))
        print(
            f"{name}: train={model.execution_time:.3f}s (Platt={model.calibration_time:.3f}s), "
            f"n_sv={model.n_support_vectors_}, Acc={acc:.4f}, IoU={iou:.4f}",
            flush=True,
        )

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_facecolor("#f2f2f2")
        ax.contourf(X, Y, pred.astype(float), levels=[0.5, 1.5], colors=["#d62728"], alpha=0.9)
        levels = [hi] if lo == 0.0 else [lo, hi]
        ax.contour(X, Y, Fv, levels=levels, colors="black", linewidths=2)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{name} (IoU={iou:.4f}, n_sv={model.n_support_vectors_})")
        ax.legend(
            handles=[
                Patch(color="#d62728", label="OASIS"),
                Line2D([0], [0], color="black", lw=2, label="biên giải tích"),
            ],
            loc="upper right",
        )
        fig.savefig(results_dir / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        panels.append(
            {
                "name": name,
                "Fv": Fv,
                "pred": pred,
                "lo": lo,
                "hi": hi,
                "iou": iou,
                "n_sv": model.n_support_vectors_,
            }
        )
        rows_detail.append(
            {
                "bai_toan": name,
                "n_init": int(ex["n_init"]),
                "n_final": int(ex["n_final"]),
                "n_evals": int(model.n_evals),
                "n_sv": int(model.n_support_vectors_),
                "acc": f"{acc:.6f}",
                "iou": f"{iou:.6f}",
                "sai_so_1_tru_iou": f"{1.0 - iou:.6f}",
                "thoi_gian_s": f"{model.execution_time:.4f}",
                "calib_time_s": f"{model.calibration_time:.4f}",
            }
        )
        rows_kq.append(
            {
                "phuong_an": "OASIS_Active_Platt",
                "bai_toan": f"SetInversion2D_{name}",
                "kich_co": f"N_tr={int(ex['n_final'])}",
                "sai_so": f"{1.0 - iou:.6f}",
                "thoi_gian_s": f"{model.execution_time:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"IoU={iou:.4f};Acc={acc:.4f};N_sv={model.n_support_vectors_};seed={int(ex['seed'])};{owner_oasis}",
            }
        )

    fig_2d, axes_2d = plt.subplots(1, len(panels), figsize=(14.5, 4.4), dpi=200)
    if len(panels) == 1:
        axes_2d = [axes_2d]
    for ax, p in zip(axes_2d, panels):
        ax.set_facecolor("#f2f2f2")
        ax.contourf(X, Y, p["pred"].astype(float), levels=[0.5, 1.5], colors=["#d62728"], alpha=0.9)
        levels = [p["hi"]] if p["lo"] == 0.0 else [p["lo"], p["hi"]]
        ax.contour(X, Y, p["Fv"], levels=levels, colors="black", linewidths=2)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{p['name']} (IoU={p['iou']:.4f}, n_sv={p['n_sv']})")
        ax.legend(
            handles=[
                Patch(color="#d62728", label="OASIS"),
                Line2D([0], [0], color="black", lw=2, label="biên giải tích"),
            ],
            loc="upper right",
            fontsize=8.5,
        )
    fig_2d.tight_layout()
    fig_2d.savefig(results_dir / "oasis_2d_examples.png", dpi=220, bbox_inches="tight")
    plt.close(fig_2d)

    # Lotka-Volterra ODE
    lv = ob["lotka_volterra"]
    lv_fn = lambda p: lv_rk4_single(
        p,
        u0=float(lv["u0"]),
        v0=float(lv["v0"]),
        p1=float(lv["p1"]),
        p3=float(lv["p3"]),
        T=float(lv["T"]),
        n_steps=int(lv["n_steps"]),
    )
    lv_model = OASIS(
        input_dim=2,
        F=lv_fn,
        low_in=lv["low_in"],
        high_in=lv["high_in"],
        low_out=[float(lv["low_out"])],
        high_out=[np.inf],
        C=float(ob["C"]),
        gamma=ob["gamma"],
        seed=int(lv["seed"]),
    )
    lv_model.active_learning(
        len_of_initial_sample=int(lv["n_init"]),
        len_of_final_sample=int(lv["n_final"]),
    )
    g_lv = np.linspace(float(lv["low_in"][0]), float(lv["high_in"][0]), int(lv["grid_size"]))
    P2, P4 = np.meshgrid(g_lv, g_lv)
    grid_lv = np.column_stack([P2.ravel(), P4.ravel()])
    pred_lv = (lv_model.predict(grid_lv) == 1).reshape(P2.shape)
    truth_lv = (
        lv_rk4_batch(
            grid_lv[:, 0],
            grid_lv[:, 1],
            u0=float(lv["u0"]),
            v0=float(lv["v0"]),
            p1=float(lv["p1"]),
            p3=float(lv["p3"]),
            T=float(lv["T"]),
            n_steps=int(lv["n_steps"]),
        )
        >= float(lv["low_out"])
    ).reshape(P2.shape)
    acc_lv = float(np.mean(pred_lv == truth_lv))
    iou_lv = float((pred_lv & truth_lv).sum() / (pred_lv | truth_lv).sum())
    print(
        f"Lotka-Volterra: train={lv_model.execution_time:.3f}s (Platt={lv_model.calibration_time:.3f}s), "
        f"n_sv={lv_model.n_support_vectors_}, Acc={acc_lv:.4f}, IoU={iou_lv:.4f}",
        flush=True,
    )

    X_act = np.asarray(lv_model.X_train[int(lv["n_init"]) :])
    y_act = np.asarray(lv_model.Y_train[int(lv["n_init"]) :])
    fig_lv, axes_lv = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=200)
    axes_lv[0].scatter(X_act[y_act == 1, 0], X_act[y_act == 1, 1], c="#d62728", s=14, marker="^", label="Trong tập (+1)")
    axes_lv[0].scatter(X_act[y_act == -1, 0], X_act[y_act == -1, 1], c="#1f77b4", s=14, marker="o", label="Ngoài tập (-1)")
    axes_lv[0].set_title(f"{int(lv['n_final']) - int(lv['n_init'])} điểm Active Learning quanh biên")
    axes_lv[0].set_xlabel(r"$p_2$")
    axes_lv[0].set_ylabel(r"$p_4$")
    axes_lv[0].set_xlim(lv["low_in"][0], lv["high_in"][0])
    axes_lv[0].set_ylim(lv["low_in"][1], lv["high_in"][1])
    axes_lv[0].legend(frameon=False, fontsize=8.5)

    axes_lv[1].contourf(P2, P4, pred_lv.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#1f77b4", "#d62728"], alpha=0.85)
    axes_lv[1].set_title(f"OASIS (Acc={acc_lv*100:.2f}%, IoU={iou_lv:.4f})")
    axes_lv[1].set_xlabel(r"$p_2$")
    axes_lv[1].set_ylabel(r"$p_4$")

    axes_lv[2].contourf(P2, P4, truth_lv.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#1f77b4", "#d62728"], alpha=0.85)
    axes_lv[2].set_title(f"Ground Truth (RK4, lưới {lv['grid_size']}x{lv['grid_size']})")
    axes_lv[2].set_xlabel(r"$p_2$")
    axes_lv[2].set_ylabel(r"$p_4$")

    fig_lv.tight_layout()
    fig_lv.savefig(results_dir / "lotka_volterra.png", dpi=250, bbox_inches="tight")
    plt.close(fig_lv)

    rows_detail.append(
        {
            "bai_toan": "Lotka_Volterra_ODE",
            "n_init": int(lv["n_init"]),
            "n_final": int(lv["n_final"]),
            "n_evals": int(lv_model.n_evals),
            "n_sv": int(lv_model.n_support_vectors_),
            "acc": f"{acc_lv:.6f}",
            "iou": f"{iou_lv:.6f}",
            "sai_so_1_tru_iou": f"{1.0 - iou_lv:.6f}",
            "thoi_gian_s": f"{lv_model.execution_time:.4f}",
            "calib_time_s": f"{lv_model.calibration_time:.4f}",
        }
    )
    rows_kq.append(
        {
            "phuong_an": "OASIS_Active_Platt",
            "bai_toan": "ODE_Lotka_Volterra",
            "kich_co": f"N_tr={int(lv['n_final'])}",
            "sai_so": f"{1.0 - iou_lv:.6f}",
            "thoi_gian_s": f"{lv_model.execution_time:.4f}",
            "bo_nho_byte": "",
            "ghi_chu": f"IoU={iou_lv:.4f};Acc={acc_lv:.4f};N_sv={lv_model.n_support_vectors_};seed={int(lv['seed'])};{owner_oasis}",
        }
    )
    _write_csv(results_dir / "oasis_benchmarks.csv", list(rows_detail[0].keys()), rows_detail)
    _write_csv(
        results_dir / "ket_qua_oasis.csv",
        ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s", "bo_nho_byte", "ghi_chu"],
        rows_kq,
    )
    return rows_kq


def run_hmm_experiments(cfg: dict[str, Any], results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chạy thí nghiệm HMM ngắn (L=20) và HMM dài (L=200, 5 seeds + tự dừng Split-half W1)."""
    hmm_cfg = cfg["hmm"]
    s_cfg = cfg["hmm_short"]
    l_cfg = cfg["hmm_long"]
    owner_abc = cfg["project"]["thanh_vien"]["tv1"]

    gamma = float(hmm_cfg["gamma"])
    n_ref = int(hmm_cfg["reference_samples"])
    ref_seed = int(hmm_cfg["reference_seed"])
    grid_size = int(hmm_cfg["exact_grid_size"])
    rows_kq: list[dict[str, Any]] = []

    # ---- L=20 (Thí nghiệm nghịch) ----
    obs20 = str(s_cfg["obs_str"])
    eps20 = float(s_cfg["eps"])
    bins20 = np.linspace(0.0, 1.0, int(s_cfg["n_bins"]) + 1)
    th20, true_dens20, true_bins20 = compute_exact_true_posterior(obs20, gamma, bins20, grid_size=grid_size)
    abc_lim20, acc_rate20 = compute_abc_asymptotic_limit(obs20, gamma, eps20, bins20, n_ref=n_ref, seed=ref_seed)
    bc20 = 0.5 * (bins20[:-1] + bins20[1:])

    seed20 = int(s_cfg["seed"])
    n_s20 = int(s_cfg["n_samples"])
    pure20 = Pure_ABCRejection(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps20, observed_data=obs20, gamma=gamma, seed=seed20)
    acc_pure20 = pure20.run_fixed(n_samples=n_s20)

    abc20 = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps20, observed_data=obs20, length_of_stimulate=int(s_cfg["n_init"]), gamma=gamma, seed=seed20)
    mod20 = abc20.train(n_extra=int(s_cfg["n_extra"]), C=float(s_cfg["C"]), oasis_gamma=float(s_cfg["oasis_gamma"]))
    acc_oasis20, _ = abc20.run_fixed(n_samples=n_s20, tau=float(s_cfg["tau"]))
    cands20 = np.random.default_rng(seed20).uniform(0.0, 1.0, (n_s20, 1))
    acc_hard20 = cands20[mod20.predict(cands20) == 1]

    tvd_p20, w1_p20 = compute_metrics(acc_pure20, abc_lim20, bins20)
    tvd_o20, w1_o20 = compute_metrics(acc_oasis20, abc_lim20, bins20)
    tvd_h20, w1_h20 = compute_metrics(acc_hard20, abc_lim20, bins20)

    df_l20 = pd.DataFrame(
        [
            {"Phương pháp": "Pure ABC Rejection", "n_acc": len(acc_pure20), "Calls_inf": pure20.n_sim_calls, "Time_train(s)": 0.0, "Time_inf(s)": round(pure20.execution_time, 4), "Time_total(s)": round(pure20.execution_time, 4), "TVD vs Target": round(tvd_p20, 4), "W1 vs Target": round(w1_p20, 4)},
            {"Phương pháp": "OASIS Lọc mềm + Kiểm định", "n_acc": len(acc_oasis20), "Calls_inf": abc20.n_sim_calls_inference, "Time_train(s)": round(abc20.execution_time_OASIS, 4), "Time_inf(s)": round(abc20.execution_time_ABC, 4), "Time_total(s)": round(abc20.execution_time_OASIS + abc20.execution_time_ABC, 4), "TVD vs Target": round(tvd_o20, 4), "W1 vs Target": round(w1_o20, 4)},
            {"Phương pháp": "OASIS Biên cứng (predict==1)", "n_acc": len(acc_hard20), "Calls_inf": 0, "Time_train(s)": round(abc20.execution_time_OASIS, 4), "Time_inf(s)": 0.0, "Time_total(s)": round(abc20.execution_time_OASIS, 4), "TVD vs Target": round(tvd_h20, 4), "W1 vs Target": round(w1_h20, 4)},
        ]
    )
    df_l20.to_csv(results_dir / "hmm_short_l20.csv", index=False)

    rows_kq.append(
        {
            "phuong_an": "Pure_ABCRejection",
            "bai_toan": "HMM_Short_L20_eps2",
            "kich_co": f"M={n_s20}",
            "sai_so": f"{tvd_p20:.6f}",
            "thoi_gian_s": f"{pure20.execution_time:.4f}",
            "bo_nho_byte": "",
            "ghi_chu": f"W1={w1_p20:.6f};n_acc={len(acc_pure20)};calls={pure20.n_sim_calls};seed={seed20};{owner_abc}",
        }
    )
    rows_kq.append(
        {
            "phuong_an": "OASIS_ABC_Soft",
            "bai_toan": "HMM_Short_L20_eps2",
            "kich_co": f"M={n_s20}",
            "sai_so": f"{tvd_o20:.6f}",
            "thoi_gian_s": f"{abc20.execution_time_OASIS + abc20.execution_time_ABC:.4f}",
            "bo_nho_byte": "",
            "ghi_chu": f"W1={w1_o20:.6f};n_acc={len(acc_oasis20)};calls_inf={abc20.n_sim_calls_inference};seed={seed20};{owner_abc}",
        }
    )

    # ---- L=200 ----
    L200 = int(l_cfg["L"])
    eps200 = float(l_cfg["eps"])
    obs200 = generate_hmm_observation(L200, float(l_cfg["theta_true_obs"]), gamma, int(l_cfg["obs_seed"]))
    abc_prof = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=int(l_cfg["n_init"]), gamma=gamma, seed=4)
    mod_prof = abc_prof.train(n_extra=int(l_cfg["n_extra"]), C=float(l_cfg["C"]), oasis_gamma=float(l_cfg["oasis_gamma"]))

    fig1, axes1 = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    axes1[0].plot(th20, true_dens20, "k-", lw=2.2, label="True Posterior (Exact HMM)")
    axes1[0].plot(bc20, abc_lim20 * 10, "o--", color="#e09f1f", lw=1.8, label=r"Target ABC ($\varepsilon=2$, 1M mẫu)")
    axes1[0].hist(acc_pure20.ravel(), bins=bins20, density=True, histtype="step", lw=2.0, color="#1f77b4", label=f"Pure ABC (TVD={tvd_p20:.3f})")
    axes1[0].hist(acc_oasis20.ravel(), bins=bins20, density=True, alpha=0.45, color="#d95f02", edgecolor="#a63603", label=f"OASIS Lọc mềm+Kiểm định (TVD={tvd_o20:.3f})")
    axes1[0].hist(acc_hard20.ravel(), bins=bins20, density=True, histtype="step", ls=":", lw=2.2, color="#984ea3", label=f"OASIS Biên cứng (TVD={tvd_h20:.3f})")
    axes1[0].set_title(r"Bài toán HMM ngắn ($L=20, \varepsilon=2$): Lọc mềm vs Biên cứng")
    axes1[0].set_xlabel(r"$\theta$")
    axes1[0].set_ylabel("Mật độ hậu nghiệm")
    axes1[0].set_xlim(0, 1)
    axes1[0].grid(alpha=0.35, ls="--")
    axes1[0].legend(frameon=False, fontsize=8.6)

    grid_th = np.linspace(0.02, 0.98, 25)
    a_emp = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=10, gamma=gamma, seed=77)
    p_acc_emp = [np.mean([0 <= a_emp.rho([float(thv)]) <= eps200 for _ in range(300)]) for thv in grid_th]
    dense_th = np.linspace(0, 1, 400).reshape(-1, 1)
    platt_probs = mod_prof.predict_proba(dense_th)
    pass_frac = float(np.mean(platt_probs >= float(l_cfg["tau"])))
    axes1[1].plot(grid_th, p_acc_emp, "o-", color="#1f77b4", lw=2.0, ms=4.5, label=r"$P(\rho(\theta)\leq 4 \mid \theta)$ thực nghiệm")
    axes1[1].plot(dense_th.ravel(), platt_probs, "-", color="#d95f02", lw=2.3, label=r"Platt scaling $\hat{p}(\theta)$ (OASIS)")
    axes1[1].axhline(float(l_cfg["tau"]), color="#2ca02c", ls="--", lw=1.8, label=rf"Ngưỡng lọc mềm $\tau = {l_cfg['tau']}$")
    axes1[1].fill_between(dense_th.ravel(), 0, 0.55, where=(platt_probs >= float(l_cfg["tau"])), color="#d95f02", alpha=0.12, label=rf"Miền giữ lại $A_\tau$ ({pass_frac*100:.1f}% không gian)")
    axes1[1].set_title(r"Bài toán HMM dài ($L=200, \varepsilon=4$): Xác suất chấp nhận và bộ lọc mềm")
    axes1[1].set_xlabel(r"$\theta$")
    axes1[1].set_ylabel("Xác suất chấp nhận")
    axes1[1].set_xlim(0, 1)
    axes1[1].set_ylim(0, 0.55)
    axes1[1].grid(alpha=0.35, ls="--")
    axes1[1].legend(frameon=False, fontsize=8.6)
    fig1.tight_layout()
    fig1.savefig(results_dir / "abc_hmm_regimes_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig1)

    bins200 = np.linspace(0.0, 1.0, int(l_cfg["n_bins"]) + 1)
    th200, true_dens200, true_bins200 = compute_exact_true_posterior(obs200, gamma, bins200, grid_size=grid_size)
    abc_lim200, acc_rate200 = compute_abc_asymptotic_limit(obs200, gamma, eps200, bins200, n_ref=n_ref, seed=ref_seed)
    bc200 = 0.5 * (bins200[:-1] + bins200[1:])
    floor_tvd200 = 0.5 * float(np.sum(np.abs(abc_lim200 - true_bins200)))
    floor_w1_200 = float(wasserstein_distance(bc200, bc200, abc_lim200, true_bins200))

    seeds = [int(s) for s in l_cfg["seeds"]]
    total_samples = int(l_cfg["total_samples"])
    batch_size = int(l_cfg["batch_size"])
    n_init_200, n_extra_200 = int(l_cfg["n_init"]), int(l_cfg["n_extra"])
    C_200, og_200, tau_200 = float(l_cfg["C"]), float(l_cfg["oasis_gamma"]), float(l_cfg["tau"])
    min_acc_200, chk_g_200 = int(l_cfg["min_accepted"]), float(l_cfg["check_growth"])

    pure_runs, oasis_runs = [], []
    trained_models: dict[int, OASIS] = {}
    err_decomp_rows = []
    last_pure_samples = np.empty(0)
    last_oasis_samples = np.empty(0)

    for sd in seeds:
        p = Pure_ABCRejection(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, gamma=gamma, seed=sd)
        acc_p, hist_p = p.run_adaptive(max_samples=total_samples, batch_size=batch_size, stop_tol=None, min_accepted=min_acc_200, check_growth=chk_g_200)
        a = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=n_init_200, gamma=gamma, seed=sd)
        mod = a.train(n_extra=n_extra_200, C=C_200, oasis_gamma=og_200)
        trained_models[sd] = mod
        acc_o, hist_o = a.run_adaptive(max_samples=total_samples, batch_size=batch_size, tau=tau_200, model=mod, stop_tol=None, min_accepted=min_acc_200, check_growth=chk_g_200)

        p_tvd_curve = [compute_metrics(acc_p[: r["n_accepted"]], abc_lim200, bins200)[0] for r in hist_p]
        p_w1_curve = [compute_metrics(acc_p[: r["n_accepted"]], abc_lim200, bins200)[1] for r in hist_p]
        o_tvd_curve = [compute_metrics(acc_o[: r["n_accepted"]], abc_lim200, bins200)[0] for r in hist_o]
        o_w1_curve = [compute_metrics(acc_o[: r["n_accepted"]], abc_lim200, bins200)[1] for r in hist_o]

        pure_runs.append({"t": [r["elapsed_time"] for r in hist_p], "calls": [r["n_sim_calls_total"] for r in hist_p], "acc": [r["n_accepted"] for r in hist_p], "split_w1": [r["split_w1"] if r["split_w1"] is not None else np.nan for r in hist_p], "tvd": p_tvd_curve, "w1": p_w1_curve})
        oasis_runs.append({"t_train": a.execution_time_OASIS, "pass_rate": a.pass_rate, "n_sv": mod.n_support_vectors_, "t_inf": [r["elapsed_time"] for r in hist_o], "t_tot": [r["total_elapsed_time"] for r in hist_o], "calls_inf": [r["n_sim_calls_inf"] for r in hist_o], "calls_tot": [r["n_sim_calls_total"] for r in hist_o], "acc": [r["n_accepted"] for r in hist_o], "split_w1": [r["split_w1"] if r["split_w1"] is not None else np.nan for r in hist_o], "tvd": o_tvd_curve, "w1": o_w1_curve})

        tvd_p_true, w1_p_true = compute_metrics(acc_p, true_bins200, bins200)
        tvd_o_true, w1_o_true = compute_metrics(acc_o, true_bins200, bins200)
        err_decomp_rows.append(
            {
                "seed": sd,
                "floor_tvd": floor_tvd200,
                "floor_w1": floor_w1_200,
                "pure_tvd_vs_target": p_tvd_curve[-1],
                "pure_w1_vs_target": p_w1_curve[-1],
                "oasis_tvd_vs_target": o_tvd_curve[-1],
                "oasis_w1_vs_target": o_w1_curve[-1],
                "pure_tvd_vs_exact": tvd_p_true,
                "pure_w1_vs_exact": w1_p_true,
                "oasis_tvd_vs_exact": tvd_o_true,
                "oasis_w1_vs_exact": w1_o_true,
            }
        )
        rows_kq.append(
            {
                "phuong_an": "Pure_ABCRejection",
                "bai_toan": "HMM_Long_L200_eps4",
                "kich_co": f"M={total_samples}",
                "sai_so": f"{p_w1_curve[-1]:.6f}",
                "thoi_gian_s": f"{p.execution_time:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"TVD={p_tvd_curve[-1]:.6f};n_acc={len(acc_p)};calls={p.n_sim_calls};seed={sd};{owner_abc}",
            }
        )
        rows_kq.append(
            {
                "phuong_an": "OASIS_ABC_Soft",
                "bai_toan": "HMM_Long_L200_eps4",
                "kich_co": f"M={total_samples}",
                "sai_so": f"{o_w1_curve[-1]:.6f}",
                "thoi_gian_s": f"{a.execution_time_OASIS + a.execution_time_ABC:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"TVD={o_tvd_curve[-1]:.6f};n_acc={len(acc_o)};calls_inf={a.n_sim_calls_inference};alpha={a.pass_rate:.4f};seed={sd};{owner_abc}",
            }
        )
        if sd == seeds[-1]:
            last_pure_samples = acc_p.ravel()
            last_oasis_samples = acc_o.ravel()

    pd.DataFrame(err_decomp_rows).to_csv(results_dir / "error_decomposition.csv", index=False)

    def _agg(runs, key):
        arr = np.array([r[key] for r in runs], dtype=float)
        return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)

    p_t_m, p_t_s = _agg(pure_runs, "t")
    p_tvd_m, p_tvd_s = _agg(pure_runs, "tvd")
    p_w1_m, p_w1_s = _agg(pure_runs, "w1")
    p_calls_m, _ = _agg(pure_runs, "calls")
    p_acc_m, _ = _agg(pure_runs, "acc")
    p_sw_m, p_sw_s = _agg(pure_runs, "split_w1")

    o_tinf_m, o_tinf_s = _agg(oasis_runs, "t_inf")
    o_ttot_m, o_ttot_s = _agg(oasis_runs, "t_tot")
    o_tvd_m, o_tvd_s = _agg(oasis_runs, "tvd")
    o_w1_m, o_w1_s = _agg(oasis_runs, "w1")
    o_callsi_m, o_callsi_s = _agg(oasis_runs, "calls_inf")
    o_callst_m, _ = _agg(oasis_runs, "calls_tot")
    o_acc_m, _ = _agg(oasis_runs, "acc")
    o_sw_m, o_sw_s = _agg(oasis_runs, "split_w1")

    t_tr_m, t_tr_s = float(np.mean([r["t_train"] for r in oasis_runs])), float(np.std([r["t_train"] for r in oasis_runs]))
    pass_m, pass_s = float(np.mean([r["pass_rate"] for r in oasis_runs])), float(np.std([r["pass_rate"] for r in oasis_runs]))
    nsv_m = float(np.mean([r["n_sv"] for r in oasis_runs]))
    p_03_idx = np.where(p_tvd_m < 0.03)[0]
    o_03_idx = np.where(o_tvd_m < 0.03)[0]
    p_03_calls = int(p_calls_m[p_03_idx[0]]) if len(p_03_idx) else 0
    o_03_calls = float(o_callsi_m[o_03_idx[0]]) if len(o_03_idx) else 0.0
    dt_save = (p_t_m[-1] - o_tinf_m[-1]) / total_samples
    breakeven_cands = int(t_tr_m / dt_save) if dt_save > 0 else None

    df_2a = pd.DataFrame(
        [
            ("Thời gian Train OASIS (s)", "0", f"{t_tr_m:.3f} ± {t_tr_s:.3f} (N_sv={nsv_m:.1f})"),
            ("Tỷ lệ lọt lọc mềm (alpha)", "1.000", f"{pass_m:.3f} ± {pass_s:.3f}"),
            ("Thời gian Inference (s)", f"{p_t_m[-1]:.3f}", f"{o_tinf_m[-1]:.3f} ({p_t_m[-1]/o_tinf_m[-1]:.2f}x)"),
            ("Tổng thời gian Train + Inf (s)", f"{p_t_m[-1]:.3f}", f"{o_ttot_m[-1]:.3f}"),
            ("Số lần gọi stimulate() pha Inf", f"{int(p_calls_m[-1]):,}", f"{o_callsi_m[-1]:,.1f} (-{(1-o_callsi_m[-1]/p_calls_m[-1])*100:.1f}%)"),
            ("Số mẫu chấp nhận cuối", f"{p_acc_m[-1]:,.1f}", f"{o_acc_m[-1]:,.1f} (recall {o_acc_m[-1]/p_acc_m[-1]*100:.2f}%)"),
            ("Thông lượng mẫu/giây (Inf)", f"{p_acc_m[-1]/p_t_m[-1]:,.1f}", f"{o_acc_m[-1]/o_tinf_m[-1]:,.1f}"),
            ("Sai số TVD vs Target cuối", f"{p_tvd_m[-1]:.4f}", f"{o_tvd_m[-1]:.4f}"),
            ("Sai số W1 vs Target cuối", f"{p_w1_m[-1]:.5f}", f"{o_w1_m[-1]:.5f}"),
            ("Lần gọi Inf đạt mốc TVD < 0.03", f"{p_03_calls:,}", f"{o_03_calls:,.1f}"),
            ("Điểm hòa vốn ngoại suy M* (ứng viên)", "--", f"{breakeven_cands:,}" if breakeven_cands else "N/A"),
        ],
        columns=["Chỉ số đánh giá", "Pure_ABCRejection", "OASIS + ABC (tau=0.05)"],
    )
    df_2a.to_csv(results_dir / "bang_tong_hop_l200.csv", index=False)

    ci_rows = []
    for mname, metric, vals in [
        ("Pure_ABCRejection", "TVD_vs_Target", [r["tvd"][-1] for r in pure_runs]),
        ("Pure_ABCRejection", "W1_vs_Target", [r["w1"][-1] for r in pure_runs]),
        ("OASIS_ABC_Soft", "TVD_vs_Target", [r["tvd"][-1] for r in oasis_runs]),
        ("OASIS_ABC_Soft", "W1_vs_Target", [r["w1"][-1] for r in oasis_runs]),
        ("OASIS_ABC_Soft", "Pass_rate_alpha", [r["pass_rate"] for r in oasis_runs]),
        ("OASIS_ABC_Soft", "Calls_inf", [r["calls_inf"][-1] for r in oasis_runs]),
    ]:
        st = summarize_with_ci(vals, seed=seeds[0])
        ci_rows.append({"phuong_an": mname, "chi_so": metric, **st})
    pd.DataFrame(ci_rows).to_csv(results_dir / "uncertainty_ci.csv", index=False)

    # Hình 2: abc_anytime_convergence.png
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    axes2[0, 0].plot(p_t_m, p_tvd_m, "-", color="#1f77b4", lw=2.2, label="Pure ABC Rejection")
    axes2[0, 0].fill_between(p_t_m, p_tvd_m - p_tvd_s, p_tvd_m + p_tvd_s, color="#1f77b4", alpha=0.18)
    axes2[0, 0].plot(o_tinf_m, o_tvd_m, "-", color="#d95f02", lw=2.2, label="OASIS + ABC (chỉ pha Inference)")
    axes2[0, 0].fill_between(o_tinf_m, o_tvd_m - o_tvd_s, o_tvd_m + o_tvd_s, color="#d95f02", alpha=0.18)
    axes2[0, 0].axhline(0.03, color="#555555", ls=":", lw=1.4, label="Mốc hội tụ TVD = 0.03")
    axes2[0, 0].set_title("(a) Hội tụ TVD theo thời gian Inference (mean ± std, 5 seeds)")
    axes2[0, 0].set_xlabel("Thời gian Inference (giây)")
    axes2[0, 0].set_ylabel("TVD so với Target ABC")
    axes2[0, 0].grid(alpha=0.35, ls="--")
    axes2[0, 0].legend(frameon=False, fontsize=9)

    axes2[0, 1].plot(p_t_m, p_w1_m, "-", color="#1f77b4", lw=2.2, label="Pure ABC Rejection")
    axes2[0, 1].fill_between(p_t_m, p_w1_m - p_w1_s, p_w1_m + p_w1_s, color="#1f77b4", alpha=0.18)
    axes2[0, 1].plot(o_tinf_m, o_w1_m, "-", color="#d95f02", lw=2.2, label="OASIS + ABC (chỉ pha Inference)")
    axes2[0, 1].fill_between(o_tinf_m, o_w1_m - o_w1_s, o_w1_m + o_w1_s, color="#d95f02", alpha=0.18)
    axes2[0, 1].set_title(r"(b) Hội tụ Wasserstein-1 ($W_1$) theo thời gian Inference")
    axes2[0, 1].set_xlabel("Thời gian Inference (giây)")
    axes2[0, 1].set_ylabel(r"$W_1$ so với Target ABC")
    axes2[0, 1].grid(alpha=0.35, ls="--")
    axes2[0, 1].legend(frameon=False, fontsize=9)

    axes2[1, 0].plot(p_t_m, p_acc_m, "-", color="#1f77b4", lw=2.2, label="Pure ABC Rejection")
    axes2[1, 0].plot(o_ttot_m, o_acc_m, "-", color="#2ca02c", lw=2.2, label=f"OASIS + ABC (Train {t_tr_m:.2f}s + Inf)")
    axes2[1, 0].plot(o_tinf_m, o_acc_m, "--", color="#d95f02", lw=1.8, label="OASIS + ABC (chỉ pha Inference)")
    axes2[1, 0].set_title("(c) Số mẫu chấp nhận theo thời gian tích lũy (Inf vs Train+Inf)")
    axes2[1, 0].set_xlabel("Thời gian tích lũy (giây)")
    axes2[1, 0].set_ylabel("Số mẫu hậu nghiệm được chấp nhận")
    axes2[1, 0].grid(alpha=0.35, ls="--")
    axes2[1, 0].legend(frameon=False, fontsize=8.8)

    axes2[1, 1].plot(p_calls_m, p_tvd_m, "-", color="#1f77b4", lw=2.2, label="Pure ABC Rejection")
    axes2[1, 1].fill_between(p_calls_m, p_tvd_m - p_tvd_s, p_tvd_m + p_tvd_s, color="#1f77b4", alpha=0.18)
    axes2[1, 1].plot(o_callsi_m, o_tvd_m, "-", color="#d95f02", lw=2.2, label="OASIS + ABC (calls pha Inference)")
    axes2[1, 1].plot(o_callst_m, o_tvd_m, "--", color="#2ca02c", lw=1.8, label=f"OASIS + ABC (gồm {n_init_200+n_extra_200} calls Train)")
    axes2[1, 1].set_xscale("log")
    axes2[1, 1].set_title("(d) Độ phức tạp Oracle: TVD theo số lần gọi stimulate()")
    axes2[1, 1].set_xlabel("Số lần gọi hàm mô phỏng stimulate() (thang log)")
    axes2[1, 1].set_ylabel("TVD so với Target ABC")
    axes2[1, 1].grid(True, which="both", alpha=0.35, ls="--")
    axes2[1, 1].legend(frameon=False, fontsize=8.8)

    fig2.suptitle(rf"Hội tụ hậu nghiệm theo thời gian thực trên HMM ($L={L200}, \varepsilon={int(eps200)}, \gamma={gamma}$)", fontsize=13, y=1.01)
    fig2.tight_layout()
    fig2.savefig(results_dir / "abc_anytime_convergence.png", dpi=250, bbox_inches="tight")
    plt.close(fig2)

    # Hình 3: abc_l200_posterior.png
    fig3, axes3 = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200, sharey=True)
    axes3[0].hist(last_pure_samples, bins=bins200, density=True, color="#4c8cb5", edgecolor="black", alpha=0.75, label=f"Pure ABC (M={total_samples:,}, acc={len(last_pure_samples):,})")
    axes3[0].plot(th200, true_dens200, "k-", lw=2.2, label="True Posterior (Exact HMM)")
    axes3[0].plot(bc200, abc_lim200 * len(bc200), "o--", color="#e09f1f", lw=1.6, ms=4, label=r"Target ABC ($\varepsilon=4$, 1M mẫu)")
    axes3[0].set_title(f"Pure ABC Rejection (Time = {p_t_m[-1]:.2f}s, calls = {total_samples:,})")
    axes3[0].set_xlabel(r"$\theta$")
    axes3[0].set_ylabel("Mật độ hậu nghiệm")
    axes3[0].set_xlim(0, 1)
    axes3[0].grid(axis="y", alpha=0.35, ls="--")
    axes3[0].legend(frameon=False, fontsize=8.8)

    axes3[1].hist(last_oasis_samples, bins=bins200, density=True, color="#d95f02", edgecolor="black", alpha=0.75, label=f"OASIS Lọc mềm+Kiểm định (acc={len(last_oasis_samples):,})")
    axes3[1].plot(th200, true_dens200, "k-", lw=2.2, label="True Posterior (Exact HMM)")
    axes3[1].plot(bc200, abc_lim200 * len(bc200), "o--", color="#e09f1f", lw=1.6, ms=4, label=r"Target ABC ($\varepsilon=4$, 1M mẫu)")
    axes3[1].set_title(f"OASIS + ABC (Inf = {o_tinf_m[-1]:.2f}s, calls = {int(o_callsi_m[-1]):,})")
    axes3[1].set_xlabel(r"$\theta$")
    axes3[1].set_xlim(0, 1)
    axes3[1].grid(axis="y", alpha=0.35, ls="--")
    axes3[1].legend(frameon=False, fontsize=8.8)
    fig3.suptitle(rf"So sánh phân phối hậu nghiệm trên $L={L200}, \varepsilon={int(eps200)}$ (M = {total_samples:,} ứng viên)", fontsize=13, y=1.02)
    fig3.tight_layout()
    fig3.savefig(results_dir / "abc_l200_posterior.png", dpi=250, bbox_inches="tight")
    plt.close(fig3)

    # Hình 4: abc_metrics_dashboard.png
    fig4, axes4 = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=200)
    x_pos = np.arange(2)
    axes4[0].bar(x_pos - 0.18, [p_t_m[-1], p_t_m[-1]], width=0.34, yerr=[p_t_s[-1], p_t_s[-1]], capsize=4, color="#1f77b4", label="Pure ABC")
    axes4[0].bar(x_pos + 0.18, [o_tinf_m[-1], o_ttot_m[-1]], width=0.34, yerr=[o_tinf_s[-1], o_ttot_s[-1]], capsize=4, color="#d95f02", label="OASIS + ABC")
    axes4[0].set_xticks(x_pos)
    axes4[0].set_xticklabels(["Chỉ pha Inf", "Tổng Train+Inf"])
    axes4[0].set_ylabel("Thời gian (giây)")
    axes4[0].set_title("(a) So sánh thời gian thực thi")
    axes4[0].grid(axis="y", alpha=0.35, ls="--")
    axes4[0].legend(frameon=False, fontsize=8.8)

    axes4[1].bar(["Pure Calls", "OASIS Calls Inf"], [p_calls_m[-1] / 1000.0, o_callsi_m[-1] / 1000.0], yerr=[0.0, o_callsi_s[-1] / 1000.0], capsize=4, color=["#1f77b4", "#d95f02"], width=0.5)
    axes4[1].set_ylabel("Nghìn lần gọi stimulate()")
    axes4[1].set_title(rf"(b) Chi phí mô phỏng ($\alpha={pass_m:.2f}$)")
    axes4[1].grid(axis="y", alpha=0.35, ls="--")

    tp_pure = p_acc_m[-1] / p_t_m[-1]
    tp_oasis = o_acc_m[-1] / o_tinf_m[-1]
    axes4[2].bar(["Pure (mẫu/s)", "OASIS Inf (mẫu/s)"], [tp_pure, tp_oasis], color=["#1f77b4", "#2ca02c"], width=0.5)
    axes4[2].set_ylabel("Thông lượng (mẫu chấp nhận / giây)")
    axes4[2].set_title(f"(c) Thông lượng & TVD ({p_tvd_m[-1]:.3f} vs {o_tvd_m[-1]:.3f})")
    axes4[2].grid(axis="y", alpha=0.35, ls="--")
    fig4.tight_layout()
    fig4.savefig(results_dir / "abc_metrics_dashboard.png", dpi=250, bbox_inches="tight")
    plt.close(fig4)

    # ---- Phần 2B: Tự dừng Split-half W1 ----
    sh_cfg = l_cfg["split_half_self_stop"]
    stop_tol = float(sh_cfg["stop_tol"])
    patience = int(sh_cfg["patience"])
    stop_p_rows, stop_o_rows = [], []

    for sd in seeds:
        ps = Pure_ABCRejection(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, gamma=gamma, seed=sd)
        acc_ps, h_ps = ps.run_adaptive(max_samples=total_samples, batch_size=batch_size, stop_tol=stop_tol, patience=patience, min_accepted=min_acc_200, check_growth=chk_g_200)
        tvd_ps, w1_ps = compute_metrics(acc_ps, abc_lim200, bins200)
        stop_p_rows.append({"t_stop": ps.execution_time, "calls": ps.n_sim_calls, "cands": h_ps[-1]["n_candidates"], "acc": len(acc_ps), "split_w1": ps.final_split_w1, "tvd": tvd_ps, "w1": w1_ps, "overhead": ps.eval_overhead_time})

        as_ = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=n_init_200, gamma=gamma, seed=sd)
        acc_os, h_os = as_.run_adaptive(max_samples=total_samples, batch_size=batch_size, tau=tau_200, model=trained_models[sd], stop_tol=stop_tol, patience=patience, min_accepted=min_acc_200, check_growth=chk_g_200)
        tvd_os, w1_os = compute_metrics(acc_os, abc_lim200, bins200)
        stop_o_rows.append({"t_stop": as_.execution_time_ABC, "calls": as_.n_sim_calls_inference, "cands": h_os[-1]["n_candidates"], "acc": len(acc_os), "split_w1": as_.final_split_w1, "tvd": tvd_os, "w1": w1_os, "overhead": as_.eval_overhead_time})

        rows_kq.append(
            {
                "phuong_an": "Pure_ABCRejection_SelfStop",
                "bai_toan": "HMM_Long_L200_SelfStop",
                "kich_co": f"stop_tol={stop_tol}",
                "sai_so": f"{w1_ps:.6f}",
                "thoi_gian_s": f"{ps.execution_time:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"TVD={tvd_ps:.6f};split_w1={ps.final_split_w1:.6f};calls={ps.n_sim_calls};n_acc={len(acc_ps)};seed={sd};{owner_abc}",
            }
        )
        rows_kq.append(
            {
                "phuong_an": "OASIS_ABC_SelfStop",
                "bai_toan": "HMM_Long_L200_SelfStop",
                "kich_co": f"stop_tol={stop_tol}",
                "sai_so": f"{w1_os:.6f}",
                "thoi_gian_s": f"{as_.execution_time_ABC:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"TVD={tvd_os:.6f};split_w1={as_.final_split_w1:.6f};calls_inf={as_.n_sim_calls_inference};n_acc={len(acc_os)};seed={sd};{owner_abc}",
            }
        )

    df_p_s = pd.DataFrame(stop_p_rows)
    df_o_s = pd.DataFrame(stop_o_rows)
    df_2b = pd.DataFrame(
        [
            {"Phương pháp": "Pure ABC (Self-stop)", "T_stop_mean(s)": round(df_p_s["t_stop"].mean(), 4), "T_stop_std(s)": round(df_p_s["t_stop"].std(), 4), "Calls_mean": round(df_p_s["calls"].mean(), 1), "n_acc_mean": round(df_p_s["acc"].mean(), 1), "Split_W1_mean": round(df_p_s["split_w1"].mean(), 6), "TVD_mean": round(df_p_s["tvd"].mean(), 6), "W1_mean": round(df_p_s["w1"].mean(), 6)},
            {"Phương pháp": "OASIS + ABC (Self-stop)", "T_stop_mean(s)": round(df_o_s["t_stop"].mean(), 4), "T_stop_std(s)": round(df_o_s["t_stop"].std(), 4), "Calls_mean": round(df_o_s["calls"].mean(), 1), "n_acc_mean": round(df_o_s["acc"].mean(), 1), "Split_W1_mean": round(df_o_s["split_w1"].mean(), 6), "TVD_mean": round(df_o_s["tvd"].mean(), 6), "W1_mean": round(df_o_s["w1"].mean(), 6)},
        ]
    )
    df_2b.to_csv(results_dir / "bang_2b_self_stop.csv", index=False)

    fig5, axes5 = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    axes5[0].plot(p_t_m, p_sw_m, "-", color="#1f77b4", lw=2.2, label="Pure ABC: Split-half W1")
    axes5[0].fill_between(p_t_m, p_sw_m - p_sw_s, p_sw_m + p_sw_s, color="#1f77b4", alpha=0.16)
    axes5[0].plot(o_tinf_m, o_sw_m, "-", color="#d95f02", lw=2.2, label="OASIS + ABC: Split-half W1")
    axes5[0].fill_between(o_tinf_m, o_sw_m - o_sw_s, o_sw_m + o_sw_s, color="#d95f02", alpha=0.16)
    axes5[0].axhline(stop_tol, color="#2ca02c", ls="--", lw=1.8, label=f"Ngưỡng dừng stop_tol = {stop_tol}")
    axes5[0].axvline(df_p_s["t_stop"].mean(), color="#1f77b4", ls=":", lw=1.6, label=f"Pure tự dừng ~{df_p_s['t_stop'].mean():.2f}s")
    axes5[0].axvline(df_o_s["t_stop"].mean(), color="#d95f02", ls=":", lw=1.6, label=f"OASIS tự dừng ~{df_o_s['t_stop'].mean():.2f}s")
    axes5[0].set_title("(a) Quá trình giảm Split-half W1 & Điểm tự dừng")
    axes5[0].set_xlabel("Thời gian Inference (giây)")
    axes5[0].set_ylabel("Split-half Normalized W1")
    axes5[0].grid(alpha=0.35, ls="--")
    axes5[0].legend(frameon=False, fontsize=8.5)

    metrics_labels = ["T_stop (s)", "Calls (x10k)", "TVD hậu kiểm (x100)"]
    p_vals = [df_p_s["t_stop"].mean(), df_p_s["calls"].mean() / 1e4, df_p_s["tvd"].mean() * 100]
    o_vals = [df_o_s["t_stop"].mean(), df_o_s["calls"].mean() / 1e4, df_o_s["tvd"].mean() * 100]
    xp = np.arange(len(metrics_labels))
    axes5[1].bar(xp - 0.18, p_vals, width=0.34, color="#1f77b4", label="Pure ABC (Self-stop)")
    axes5[1].bar(xp + 0.18, o_vals, width=0.34, color="#d95f02", label="OASIS + ABC (Self-stop)")
    axes5[1].set_xticks(xp)
    axes5[1].set_xticklabels(metrics_labels)
    axes5[1].set_title("(b) So sánh hiệu quả & độ đúng hậu kiểm tại điểm tự dừng")
    axes5[1].grid(axis="y", alpha=0.35, ls="--")
    axes5[1].legend(frameon=False, fontsize=9)
    fig5.tight_layout()
    fig5.savefig(results_dir / "abc_split_half_stopping.png", dpi=250, bbox_inches="tight")
    plt.close(fig5)

    context = {
        "obs200": obs200,
        "gamma": gamma,
        "eps200": eps200,
        "n_init_200": n_init_200,
        "n_extra_200": n_extra_200,
        "C_200": C_200,
        "og_200": og_200,
        "tau_200": tau_200,
        "bins200": bins200,
        "abc_lim200": abc_lim200,
        "trained_models": trained_models,
    }
    return rows_kq, context


def _power_law(x, a, beta):
    return a * (x ** beta)


def run_bigo_experiment(cfg: dict[str, Any], ctx: dict[str, Any], results_dir: Path) -> list[dict[str, Any]]:
    """Đo bậc độ phức tạp thực nghiệm (hồi quy log-log >= 4 kích cỡ), cProfile và RAM."""
    b_cfg = cfg["bigo"]
    owner_abc = cfg["project"]["thanh_vien"]["tv1"]
    owner_oasis = cfg["project"]["thanh_vien"]["tv2"]
    rows_kq: list[dict[str, Any]] = []

    obs200 = ctx["obs200"]
    gamma = ctx["gamma"]
    eps200 = ctx["eps200"]
    bins200 = ctx["bins200"]
    abc_lim200 = ctx["abc_lim200"]
    ref_mod = ctx["trained_models"][int(b_cfg["ref_model_seed_index"])]
    _ = ref_mod.predict_proba(np.linspace(0, 1, 1000).reshape(-1, 1))

    M_list = [int(m) for m in b_cfg["inf_sizes"]]
    inf_reps = int(b_cfg["inf_repeats"])
    inf_seed_base = int(b_cfg["inf_seed_base"])
    t_inf_pure, t_inf_oasis = [], []

    for M in M_list:
        print(f"  [BigO-Inf] M={M}...", flush=True)
        tp, to = [], []
        last_tvd_p, last_tvd_o = 0.0, 0.0
        for rep in range(inf_reps):
            sd = inf_seed_base + rep
            pm = Pure_ABCRejection(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, gamma=gamma, seed=sd)
            acc_pm = pm.run_fixed(n_samples=M)
            tp.append(pm.execution_time)
            am = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=ctx["n_init_200"], gamma=gamma, seed=sd)
            acc_am, _ = am.run_fixed(n_samples=M, tau=ctx["tau_200"], model=ref_mod)
            to.append(am.execution_time_ABC)
            if rep == 0:
                last_tvd_p, _ = compute_metrics(acc_pm, abc_lim200, bins200)
                last_tvd_o, _ = compute_metrics(acc_am, abc_lim200, bins200)

        med_p, med_o = float(np.median(tp)), float(np.median(to))
        t_inf_pure.append(med_p)
        t_inf_oasis.append(med_o)
        rows_kq.append(
            {
                "phuong_an": "Pure_ABCRejection",
                "bai_toan": "BigO_Inference_Sweep",
                "kich_co": f"M={M}",
                "sai_so": f"{last_tvd_p:.6f}",
                "thoi_gian_s": f"{med_p:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"median_{inf_reps}_runs;seed_base={inf_seed_base};{owner_abc}",
            }
        )
        rows_kq.append(
            {
                "phuong_an": "OASIS_ABC_Soft",
                "bai_toan": "BigO_Inference_Sweep",
                "kich_co": f"M={M}",
                "sai_so": f"{last_tvd_o:.6f}",
                "thoi_gian_s": f"{med_o:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"median_{inf_reps}_runs;seed_base={inf_seed_base};{owner_abc}",
            }
        )

    N_list = [int(n) for n in b_cfg["train_sizes"]]
    tr_init = int(b_cfg["train_init"])
    tr_reps = int(b_cfg["train_repeats"])
    tr_seed_base = int(b_cfg["train_seed_base"])
    t_train_list = []

    for N_tr in N_list:
        print(f"  [BigO-Train] N_tr={N_tr}...", flush=True)
        tr_runs = []
        last_sv = 0
        for rep in range(tr_reps):
            sd = tr_seed_base + rep
            ak = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=tr_init, gamma=gamma, seed=sd)
            mod_k = ak.train(n_extra=N_tr - tr_init, C=ctx["C_200"], oasis_gamma=ctx["og_200"])
            tr_runs.append(ak.execution_time_OASIS)
            if rep == 0:
                last_sv = int(mod_k.n_support_vectors_)
        med_tr = float(np.median(tr_runs))
        t_train_list.append(med_tr)
        rows_kq.append(
            {
                "phuong_an": "OASIS_Train_Active",
                "bai_toan": "BigO_Train_Sweep",
                "kich_co": f"N_tr={N_tr}",
                "sai_so": "",
                "thoi_gian_s": f"{med_tr:.4f}",
                "bo_nho_byte": "",
                "ghi_chu": f"N_sv={last_sv};median_{tr_reps}_runs;seed_base={tr_seed_base};{owner_oasis}",
            }
        )

    M_arr = np.array(M_list, dtype=float)
    N_arr = np.array(N_list, dtype=float)
    reg_p = linregress(np.log(M_arr), np.log(np.array(t_inf_pure)))
    reg_o = linregress(np.log(M_arr), np.log(np.array(t_inf_oasis)))
    reg_tr = linregress(np.log(N_arr), np.log(np.array(t_train_list)))
    popt_p, _ = curve_fit(_power_law, M_arr, np.array(t_inf_pure), p0=[1e-5, 1.0])
    popt_o, _ = curve_fit(_power_law, M_arr, np.array(t_inf_oasis), p0=[1e-5, 1.0])
    popt_tr, _ = curve_fit(_power_law, N_arr, np.array(t_train_list), p0=[1e-5, 2.0])

    pd.DataFrame(
        [
            {"pha": "Inference_Pure_ABC", "n_sizes": len(M_list), "beta_loglog": round(reg_p.slope, 4), "beta_stderr": round(reg_p.stderr, 4), "r2_loglog": round(reg_p.rvalue ** 2, 5), "beta_curvefit": round(popt_p[1], 4)},
            {"pha": "Inference_OASIS_ABC", "n_sizes": len(M_list), "beta_loglog": round(reg_o.slope, 4), "beta_stderr": round(reg_o.stderr, 4), "r2_loglog": round(reg_o.rvalue ** 2, 5), "beta_curvefit": round(popt_o[1], 4)},
            {"pha": "Train_OASIS_Active", "n_sizes": len(N_list), "beta_loglog": round(reg_tr.slope, 4), "beta_stderr": round(reg_tr.stderr, 4), "r2_loglog": round(reg_tr.rvalue ** 2, 5), "beta_curvefit": round(popt_tr[1], 4)},
        ]
    ).to_csv(results_dir / "big_o_regression.csv", index=False)

    fig6, axes6 = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=200)
    M_dense = np.linspace(M_arr.min(), M_arr.max(), 200)
    axes6[0].loglog(M_arr, t_inf_pure, "o", color="#1f77b4", ms=6, label="Pure ABC (median)")
    axes6[0].loglog(M_dense, np.exp(reg_p.intercept) * (M_dense ** reg_p.slope), "-", color="#1f77b4", lw=2.0, label=rf"Fit Pure: $\beta={reg_p.slope:.3f}$ ($R^2={reg_p.rvalue**2:.3f}$)")
    axes6[0].loglog(M_arr, t_inf_oasis, "s", color="#d95f02", ms=6, label="OASIS Inference (median)")
    axes6[0].loglog(M_dense, np.exp(reg_o.intercept) * (M_dense ** reg_o.slope), "-", color="#d95f02", lw=2.0, label=rf"Fit OASIS: $\beta={reg_o.slope:.3f}$ ($R^2={reg_o.rvalue**2:.3f}$)")
    axes6[0].set_title(r"Empirical Big-O pha Inference (run_fixed) theo $M$")
    axes6[0].set_xlabel(r"Số ứng viên $M$ (thang log)")
    axes6[0].set_ylabel("Thời gian thực thi median (s, log)")
    axes6[0].grid(True, which="both", alpha=0.35, ls="--")
    axes6[0].legend(frameon=False, fontsize=9)

    N_dense = np.linspace(N_arr.min(), N_arr.max(), 200)
    axes6[1].loglog(N_arr, t_train_list, "^", color="#2ca02c", ms=7, label="OASIS Train (median)")
    axes6[1].loglog(N_dense, np.exp(reg_tr.intercept) * (N_dense ** reg_tr.slope), "-", color="#2ca02c", lw=2.0, label=rf"Fit Train: $\beta={reg_tr.slope:.3f}$ ($R^2={reg_tr.rvalue**2:.3f}$)")
    axes6[1].set_title(r"Empirical Big-O pha Train OASIS theo $N_{\mathrm{tr}}$")
    axes6[1].set_xlabel(r"Số điểm huấn luyện $N_{\mathrm{tr}}$ (thang log)")
    axes6[1].set_ylabel("Thời gian Train median (s, log)")
    axes6[1].grid(True, which="both", alpha=0.35, ls="--")
    axes6[1].legend(frameon=False, fontsize=9)
    fig6.tight_layout()
    fig6.savefig(results_dir / "complexity_empirical_bigo.png", dpi=250, bbox_inches="tight")
    plt.close(fig6)

    prof_M, prof_sd = int(b_cfg["profile_samples"]), int(b_cfg["profile_seed"])
    print(f"  [cProfile & tracemalloc] M={prof_M}...", flush=True)
    pr_tr = cProfile.Profile()
    a_prof = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=ctx["n_init_200"], gamma=gamma, seed=prof_sd)
    pr_tr.enable()
    mod_p = a_prof.train(n_extra=ctx["n_extra_200"], C=ctx["C_200"], oasis_gamma=ctx["og_200"])
    pr_tr.disable()
    s_tr = io.StringIO()
    pstats.Stats(pr_tr, stream=s_tr).sort_stats("tottime").print_stats(6)

    pr_inf = cProfile.Profile()
    pr_inf.enable()
    a_prof.run_fixed(n_samples=prof_M, tau=ctx["tau_200"], model=mod_p)
    pr_inf.disable()
    s_inf = io.StringIO()
    pstats.Stats(pr_inf, stream=s_inf).sort_stats("tottime").print_stats(6)
    (results_dir / "cprofile_summary.txt").write_text(
        "=== cProfile Train (Top 6) ===\n" + s_tr.getvalue() + "\n=== cProfile Inference run_fixed (Top 6) ===\n" + s_inf.getvalue(),
        encoding="utf-8",
    )

    tracemalloc.start()
    pmem = Pure_ABCRejection(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, gamma=gamma, seed=prof_sd)
    pmem.run_fixed(n_samples=prof_M)
    _, pk_pure = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    amem = ABC(input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps200, observed_data=obs200, length_of_stimulate=ctx["n_init_200"], gamma=gamma, seed=prof_sd)
    mmem = amem.train(n_extra=ctx["n_extra_200"], C=ctx["C_200"], oasis_gamma=ctx["og_200"])
    _, pk_train = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    amem.run_fixed(n_samples=prof_M, tau=ctx["tau_200"], model=mmem)
    _, pk_inf = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pd.DataFrame(
        [
            {"thanh_phan": "Pure_ABC_run_fixed", "n_samples": prof_M, "peak_bytes": int(pk_pure), "peak_kb": round(pk_pure / 1024.0, 2)},
            {"thanh_phan": "OASIS_train", "n_samples": ctx["n_init_200"] + ctx["n_extra_200"], "peak_bytes": int(pk_train), "peak_kb": round(pk_train / 1024.0, 2)},
            {"thanh_phan": "OASIS_ABC_run_fixed", "n_samples": prof_M, "peak_bytes": int(pk_inf), "peak_kb": round(pk_inf / 1024.0, 2)},
        ]
    ).to_csv(results_dir / "memory_profile.csv", index=False)

    rows_kq.append({"phuong_an": "Pure_ABCRejection", "bai_toan": "Memory_Profile_HMM", "kich_co": f"M={prof_M}", "sai_so": "", "thoi_gian_s": f"{pmem.execution_time:.4f}", "bo_nho_byte": int(pk_pure), "ghi_chu": f"tracemalloc_peak;seed={prof_sd};{owner_abc}"})
    rows_kq.append({"phuong_an": "OASIS_Train_Active", "bai_toan": "Memory_Profile_HMM", "kich_co": f"N_tr={ctx['n_init_200'] + ctx['n_extra_200']}", "sai_so": "", "thoi_gian_s": f"{amem.execution_time_OASIS:.4f}", "bo_nho_byte": int(pk_train), "ghi_chu": f"tracemalloc_peak;seed={prof_sd};{owner_oasis}"})
    rows_kq.append({"phuong_an": "OASIS_ABC_Soft", "bai_toan": "Memory_Profile_HMM", "kich_co": f"M={prof_M}", "sai_so": "", "thoi_gian_s": f"{amem.execution_time_ABC:.4f}", "bo_nho_byte": int(pk_inf), "ghi_chu": f"tracemalloc_peak;seed={prof_sd};{owner_abc}"})
    return rows_kq


def run_all_experiments(cfg: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    """Chạy toàn bộ thí nghiệm từ `config.yaml` và sinh sạch thư mục `results/`."""
    t_start = time.perf_counter()
    results_dir = root_dir / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    if cfg.get("oasis_benchmarks", {}).get("enabled", True):
        print("=== [1/3] Dang chay kiem chung OASIS (2D Set Inversion & Lotka-Volterra) ===", flush=True)
        all_rows.extend(run_oasis_benchmarks(cfg, results_dir))

    print("=== [2/3] Dang chay thi nghiem HMM (L=20, L=200 da seed, Split-half W1) ===", flush=True)
    hmm_rows, ctx = run_hmm_experiments(cfg, results_dir)
    all_rows.extend(hmm_rows)

    print("=== [3/3] Dang chay do Empirical Big-O, cProfile & tracemalloc ===", flush=True)
    all_rows.extend(run_bigo_experiment(cfg, ctx, results_dir))

    ket_qua_cols = ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
    ket_qua_path = root_dir / cfg["paths"]["ket_qua_csv"]
    _write_csv(ket_qua_path, ket_qua_cols, all_rows)

    elapsed_total = time.perf_counter() - t_start
    (results_dir / "run_log.txt").write_text(
        f"Total runtime (s): {elapsed_total:.2f}\nRows written to ket_qua.csv: {len(all_rows)}\n",
        encoding="utf-8",
    )
    return {"elapsed_s": elapsed_total, "n_rows": len(all_rows), "ket_qua_path": str(ket_qua_path)}
