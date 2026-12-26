"""
Kiểm thử tối thiểu cho kho mã nguồn OASIS + ABC (Mục 5.5 & Tiêu chí T1).
Chỉ import trực tiếp từ src/OASIS.py, src/ABC.py, src/PURE_ABC.py, src/metrics.py.
Chạy từ thư mục gốc:
    pytest -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.ABC import ABC
from src.OASIS import OASIS
from src.PURE_ABC import Pure_ABCRejection
from src.metrics import SplitHalfW1Tracker, normalize_samples, normalized_w1


def test_config_and_data_determinism():
    """Kiểm thử 1: Đọc config.yaml hợp lệ và cùng hạt giống cho kết quả ABC giống hệt nhau."""
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert "hmm_short" in cfg and "hmm_long" in cfg
    obs_str = str(cfg["hmm_short"]["obs_str"])
    gamma = float(cfg["hmm"]["gamma"])
    eps = float(cfg["hmm_short"]["eps"])

    pure1 = Pure_ABCRejection(
        input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps,
        observed_data=obs_str, gamma=gamma, seed=7,
    )
    pure2 = Pure_ABCRejection(
        input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=eps,
        observed_data=obs_str, gamma=gamma, seed=7,
    )
    acc1 = pure1.run_fixed(n_samples=400)
    acc2 = pure2.run_fixed(n_samples=400)
    assert np.array_equal(acc1, acc2)


def test_error_metrics_hand_calculated():
    """Kiểm thử 2: Kiểm tra hàm đo sai số W1 trên trường hợp nhỏ tính được bằng tay."""
    # Trường hợp 1D: W1 giữa {0.2, 0.4} và {0.6, 0.8} trên [0, 1] đúng bằng 0.4
    a = np.array([[0.2], [0.4]])
    b = np.array([[0.6], [0.8]])
    w1_val = normalized_w1(a, b)
    assert np.isclose(w1_val, 0.4, atol=1e-12)

    # Kiểm tra chuẩn hóa về [0, 1]^d
    normed = normalize_samples(np.array([[2.0, 10.0], [6.0, 20.0]]), [2.0, 0.0], [10.0, 20.0])
    assert np.allclose(normed, np.array([[0.0, 0.5], [0.5, 1.0]]), atol=1e-12)


def test_invariants_and_fault_detection():
    """
    Kiểm thử 3: Tính chất bất biến của thước đo W1 + bắt lỗi cố ý đưa vào (T1 Xuất sắc).
    """
    rng = np.random.default_rng(11)
    raw_x = rng.uniform(0.0, 1.0, size=(80, 2))
    raw_y = rng.uniform(0.0, 1.0, size=(80, 2))

    # Bất biến W1(X, X) == 0 và bất biến co giãn tuyến tính khi chuẩn hóa về [0, 1]^d
    assert np.isclose(normalized_w1(raw_x, raw_x, n_slices=32, seed=5), 0.0, atol=1e-12)
    norm_1 = (
        normalize_samples(raw_x, [0.0, 0.0], [1.0, 1.0]),
        normalize_samples(raw_y, [0.0, 0.0], [1.0, 1.0]),
    )
    norm_scaled = (
        normalize_samples(10.0 * raw_x - 3.0, [-3.0, -3.0], [7.0, 7.0]),
        normalize_samples(10.0 * raw_y - 3.0, [-3.0, -3.0], [7.0, 7.0]),
    )
    assert np.isclose(
        normalized_w1(*norm_1, n_slices=32, seed=5),
        normalized_w1(*norm_scaled, n_slices=32, seed=5),
        atol=1e-12,
    )

    # Bắt lỗi cố ý: nếu hai nửa chẵn/lẻ bị làm lệch về hai cực, SplitHalfW1Tracker không được dừng giả
    tracker = SplitHalfW1Tracker(
        low_in=[0.0], high_in=[1.0], stop_tol=0.05, patience=1, min_accepted=50, check_growth=0.0
    )
    interleaved_faulty = np.empty((100, 1))
    interleaved_faulty[0::2, 0] = 0.1
    interleaved_faulty[1::2, 0] = 0.9
    sw, should_stop = tracker.update_and_check(interleaved_faulty)
    assert sw is not None and sw > 0.7
    assert should_stop is False


def test_oasis_and_abc_integration_smoke():
    """Kiểm thử phụ: OASIS bao hình tròn đơn giản và ABC pipeline train + run_fixed xác định."""
    model = OASIS(
        input_dim=2, F=lambda x: x[0] ** 2 + x[1] ** 2,
        low_in=[-2.0, -2.0], high_in=[2.0, 2.0], low_out=[0.0], high_out=[1.0],
        C=10.0, gamma="scale", seed=0,
    )
    model.active_learning(len_of_initial_sample=40, len_of_final_sample=70)
    assert model.evaluate(n_test=500, seed=1) > 0.75

    abc = ABC(
        input_dim=1, low_in=[0.0], high_in=[1.0], low_out=0, high_out=2.0,
        observed_data="AAAABAABBAAAAAABAAAA", length_of_stimulate=20, gamma=0.8, seed=42,
    )
    mod = abc.train(n_extra=30, C=0.5, oasis_gamma=2.0)
    acc, _ = abc.run_fixed(n_samples=300, tau=0.05, model=mod)
    assert acc.ndim == 2 and acc.shape[1] == 1
