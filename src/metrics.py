import numpy as np
from scipy.stats import wasserstein_distance


def normalize_samples(samples, low_in, high_in):
    """Chuẩn hóa tập mẫu về siêu lập phương đơn vị [0, 1]^d theo miền tham số."""
    arr = np.atleast_2d(np.asarray(samples, dtype=float))
    low = np.asarray(low_in, dtype=float)
    high = np.asarray(high_in, dtype=float)
    span = np.where((high - low) > 0.0, high - low, 1.0)
    return (arr - low) / span


def normalized_w1(norm_a, norm_b, *, n_slices=64, seed=0):
    """
    Tính khoảng cách Wasserstein-1 trên mẫu đã chuẩn hóa về [0, 1]^d.
    - Với d = 1: dùng trực tiếp `scipy.stats.wasserstein_distance` (O(n log n)).
    - Với d >= 2: dùng Sliced Wasserstein-1 trên `n_slices` hướng đơn vị ngẫu nhiên.
    """
    a = np.atleast_2d(np.asarray(norm_a, dtype=float))
    b = np.atleast_2d(np.asarray(norm_b, dtype=float))
    if len(a) == 0 or len(b) == 0:
        return 1.0

    dim = a.shape[1]
    if dim == 1:
        return float(wasserstein_distance(a[:, 0], b[:, 0]))

    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_slices, dim))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.where(norms > 0.0, norms, 1.0)
    proj_a = a @ dirs.T
    proj_b = b @ dirs.T
    total = 0.0
    for s_idx in range(n_slices):
        total += float(wasserstein_distance(proj_a[:, s_idx], proj_b[:, s_idx]))
    return total / n_slices


class SplitHalfW1Tracker:
    """
    Theo dõi hội tụ nội tại giữa 2 nửa mẫu chấp nhận không chồng lấn (chẵn/lẻ).
    Chuẩn hóa tăng dần theo từng batch và chỉ sort kiểm tra khi mẫu tăng theo tỷ lệ `check_growth`
    để tránh chi phí O(M^2 log M).
    """

    def __init__(
        self,
        *,
        low_in,
        high_in,
        stop_tol=None,
        patience=2,
        min_accepted=400,
        check_growth=0.15,
        n_slices=64,
        seed=0,
    ):
        self.low_in = np.asarray(low_in, dtype=float)
        self.high_in = np.asarray(high_in, dtype=float)
        self.stop_tol = stop_tol
        self.patience = patience
        self.min_accepted = min_accepted
        self.check_growth = check_growth
        self.n_slices = n_slices
        self.seed = seed

        self._even_chunks = []
        self._odd_chunks = []
        self._total_count = 0
        self._last_checked_count = 0
        self.consecutive_ok = 0
        self.last_split_w1 = None
        self.stopped_early = False

    def update_and_check(self, batch_accepted):
        """
        Bổ sung `batch_accepted` vào 2 nửa chẵn/lẻ đã chuẩn hóa và kiểm tra điều kiện dừng.
        Trả về `(split_w1_or_None, should_stop)`.
        """
        if len(batch_accepted) > 0:
            norm_batch = normalize_samples(batch_accepted, self.low_in, self.high_in)
            # Giữ đúng tính chẵn/lẻ toàn cục bất kể kích thước từng batch
            start_parity = self._total_count & 1
            if start_parity == 0:
                even_part = norm_batch[0::2]
                odd_part = norm_batch[1::2]
            else:
                odd_part = norm_batch[0::2]
                even_part = norm_batch[1::2]
            if len(even_part) > 0:
                self._even_chunks.append(even_part)
            if len(odd_part) > 0:
                self._odd_chunks.append(odd_part)
            self._total_count += len(norm_batch)

        if self._total_count < self.min_accepted:
            return None, False

        # Chỉ kiểm tra lại khi số mẫu tăng đủ theo tỷ lệ `check_growth` (tránh O(M^2 log M))
        if (
            self._last_checked_count > 0
            and self._total_count < int(np.ceil(self._last_checked_count * (1.0 + self.check_growth)))
        ):
            return self.last_split_w1, False

        even_arr = np.vstack(self._even_chunks)
        odd_arr = np.vstack(self._odd_chunks)
        split_w1 = normalized_w1(even_arr, odd_arr, n_slices=self.n_slices, seed=self.seed)
        self._last_checked_count = self._total_count
        self.last_split_w1 = split_w1

        if self.stop_tol is not None:
            if split_w1 < self.stop_tol:
                self.consecutive_ok += 1
            else:
                self.consecutive_ok = 0
            if self.consecutive_ok >= self.patience:
                self.stopped_early = True
                return split_w1, True

        return split_w1, False
