# Kế hoạch nâng cấp Phase 2: Tách pha `train` / `run_fixed` / `run_adaptive`, Tự dừng Split-half $W_1$ & Đồng bộ Hình ảnh Notebook

> Tài liệu này nối tiếp [PLAN.md](PLAN.md), chốt thiết kế tách pha (`train` / `run_fixed` / `run_adaptive`), tối ưu tự dừng bằng **Split-half $W_1$**, thiết kế lại toàn bộ thí nghiệm trong `Notebook/ABC_cai_tien.ipynb` xoay quanh các chỉ số đánh giá và đảm bảo **100% hình ảnh ABC trong `Report/figure/` được sinh trực tiếp từ notebook**.

---

## 1. Giải đáp và chốt thiết kế API & Độ đo

### 1.1. Quy ước tên hàm mới (thống nhất giữa `ABC` và `Pure_ABCRejection`)
Giữ nguyên hai chế độ chạy tách biệt (1 batch cố định vs chạy theo batch thích nghi), đổi tên tường minh và giữ alias tương thích ngược:

| Lớp | Tên cũ | Tên mới | Vai trò |
|---|---|---|---|
| `ABC` | `train_oasis(...)` | `train(...)` *(alias `train_oasis`)* | Pha offline: huấn luyện `OASIS` (Active Learning + Platt scaling), lưu `self.model`, `self.execution_time_OASIS`, `self.n_sim_calls_train`. |
| `ABC` | `run_ABC(...)` | `run_fixed(...)` *(alias `run_ABC`)* | Chạy **1 batch cố định** đúng `n_samples` ứng viên (nhận `model` sẵn hoặc tự gọi `train()`). Dùng cho fixed-budget và đo **Empirical Big-$O$** thuần $O(M)$ không lẫn overhead dừng sớm. |
| `ABC` | `run_anytime(...)` | `run_adaptive(...)` *(alias `run_anytime`)* | Chạy **theo từng batch**, tối ưu đo **Split-half $W_1$** để tự dừng sớm khi phân phối ổn định và ghi `history`. |
| `Pure_ABCRejection` | `run(...)` | `run_fixed(...)` *(alias `run`)* | Chạy **1 batch cố định** `n_samples` ứng viên cho fixed-budget và Empirical Big-$O$. |
| `Pure_ABCRejection` | `run_anytime(...)` | `run_adaptive(...)` *(alias `run_anytime`)* | Chạy **theo từng batch** cùng logic **Split-half $W_1$** như `ABC.run_adaptive(...)` để đối chiếu công bằng 1–1. |

### 1.2. Độ đo & Tối ưu Big-$O$ cho `run_adaptive`
- **Độ đo tự dừng:** Dùng **Normalized $W_1$** trên mẫu đã chuẩn hóa về $[0, 1]^d$:
  - $d=1$: `scipy.stats.wasserstein_distance` trực tiếp trên 2 nửa mẫu không chồng lấn (`norm_even`, `norm_odd`) — không phụ thuộc số bin $K$ và bất biến thang đo.
  - $d \ge 2$: tự động dùng **Sliced Wasserstein-1 ($\text{SW}_1$)** trên $P$ hướng chiếu ngẫu nhiên ($O(P \cdot n \log n)$), tránh lời nguyền chiều $K^d$ của TVD.
- **Tránh thoái hóa thành $O(M^2 \log M)$ khi $M$ lớn:**
  - Nếu sort lại toàn bộ `norm_even` / `norm_odd` ở mọi batch cố định $B$, tổng chi phí kiểm tra tăng lên $O(\frac{M^2}{B} \log M)$.
  - Khắc phục bằng **lịch kiểm tra theo tỷ lệ tăng mẫu** (hoặc kiểm tra khi số mẫu mới thêm đạt tối thiểu tỷ lệ `check_growth=0.15`, ví dụ chỉ sort lại khi tổng mẫu tăng $\ge 15\%$ so với lần kiểm tra trước) $\Rightarrow$ giảm chi phí kiểm tra xuống còn $O(M \log M)$, đồng thời tách riêng thời gian tính metric vào `self.eval_overhead_time` (không cộng vào `execution_time_ABC`).
- **Chống dừng giả (False Early Stop):** Yêu cầu `n_accepted >= min_accepted` (ví dụ `400`), `split_w1 < stop_tol` liên tiếp `patience` lần kiểm tra, và luôn có trần `max_samples`.

---

## 2. Dọn dẹp `Report/figure/` & Thiết kế Thí nghiệm trong `Notebook/ABC_cai_tien.ipynb`

### 2.1. Nguyên tắc quản lý hình ảnh (Reproducibility)
- **Giữ nguyên 4 hình của `Notebook/OASIS.ipynb`:** `P_circle.png`, `P_ring.png`, `P_doughnut.png`, `lotka_volterra.png`.
- **Xóa toàn bộ các hình ABC cũ không có code sinh trực tiếp trong `ABC_cai_tien.ipynb`** (xóa các file cũ liên quan đến ABC trong `Report/figure/` trước khi chạy lại), sau đó mọi hình ABC trong báo cáo đều phải do chính code vẽ biểu đồ bên trong `Notebook/ABC_cai_tien.ipynb` lưu ra `Report/figure/`.

### 2.2. Cấu trúc thí nghiệm mới trong `Notebook/ABC_cai_tien.ipynb` (xoay quanh bộ chỉ số đánh giá)

#### Thí nghiệm 1: Lọc mềm + Kiểm định lại vs Biên cứng trên HMM ngắn ($L=20, \varepsilon=2$) & Hồ sơ Platt trên HMM dài ($L=200, \varepsilon=4$)
- **Chỉ số trọng tâm:** `n_acc`, `Calls_inf`, `Time_inf (s)`, `TVD vs Target`, `W1 vs Target`, `ABC Approximation Floor`.
- **Hình xuất ra `Report/figure/abc_hmm_regimes_comparison.png` (2 khung):**
  - *Trái ($L=20, \varepsilon=2$):* So sánh dạng mật độ hậu nghiệm của True Posterior, Target ABC, Pure ABC, OASIS Lọc mềm + Kiểm định và OASIS Biên cứng (`predict == 1`).
  - *Phải ($L=200, \varepsilon=4$):* Đường xác suất chấp nhận thực nghiệm $P(\rho(\theta)\le 4\mid\theta)$, đường cong Platt scaling $\hat{p}(\theta)$, ngưỡng $\tau=0.05$ và miền giữ lại $A_\tau$ (tỷ lệ lọt lọc $\alpha$).

#### Thí nghiệm 2: Đánh giá toàn diện qua 5 seeds trên HMM dài ($L=200, \varepsilon=4$) theo 2 góc nhìn
- **Phần 2A — Chế độ ngân sách đầy đủ (`run_adaptive` với `stop_tol=None`, $M=150{,}000$, 5 seeds):**
  - Xuất **Bảng tổng hợp đủ 10 chỉ số:**
    1. Thời gian Train OASIS (s) & $N_{\mathrm{sv}}$
    2. Tỷ lệ lọt lọc mềm ($\alpha$)
    3. Thời gian Inference (s) & Speedup
    4. Tổng thời gian Train + Inf (s) & Điểm hòa vốn $M^*$
    5. Số lần gọi `stimulate()` pha Inf (% giảm)
    6. Số mẫu chấp nhận cuối & Recall (%)
    7. Thông lượng mẫu chấp nhận (mẫu/giây, Inf)
    8. Sai số `TVD` vs Target ABC cuối
    9. Sai số `$W_1$` vs Target ABC cuối
    10. Số lần gọi Inf đạt mốc `TVD < 0.03`
  - **Hình xuất ra `Report/figure/abc_anytime_convergence.png` (4 khung):**
    - `(a)` Hội tụ `TVD` theo thời gian Inference (`mean ± std`, kèm mốc `0.03`).
    - `(b)` Hội tụ `$W_1$` theo thời gian Inference (`mean ± std`).
    - `(c)` Số mẫu chấp nhận theo thời gian tích lũy (`Pure` vs `OASIS Inf` vs `OASIS Train + Inf` & điểm hòa vốn).
    - `(d)` Độ phức tạp Oracle: `TVD` theo số lần gọi `stimulate()` (thang log).
  - **Hình xuất ra `Report/figure/abc_l200_posterior.png` (2 khung):** Đối chiếu histogram hậu nghiệm thu được tại $M=150{,}000$ của Pure ABC và OASIS Lọc mềm + Kiểm định với True Posterior và Target ABC.
  - **Hình xuất ra `Report/figure/abc_metrics_dashboard.png` (3 khung trực quan hóa bảng chỉ số):** Biểu đồ cột có thanh sai số (`mean ± std`) so sánh trực diện 3 nhóm chỉ số cốt lõi: Thời gian (`Inf` vs `Train+Inf`), Tiết kiệm mô phỏng (`stimulate()` calls & $\alpha$), và Hiệu suất/Chất lượng (Thông lượng mẫu/giây, `TVD`, `$W_1$`).

- **Phần 2B — Chế độ tự dừng bằng Split-half $W_1$ (`run_adaptive` với `stop_tol=0.015, patience=2, min_accepted=400`, 5 seeds):**
  - So sánh `Pure_ABCRejection.run_adaptive` và `ABC.run_adaptive` tại thời điểm tự dừng: $T_{\text{stop}}$, số calls `stimulate()`, số mẫu chấp nhận khi dừng, Split-half $W_1$ khi dừng, và **hậu kiểm `TVD` / `$W_1$` so với Target ABC Posterior** tại điểm dừng.
  - **Hình xuất ra `Report/figure/abc_split_half_stopping.png` (2 khung):**
    - *Trái:* Quá trình hội tụ của Split-half $W_1$ theo thời gian Inference (`mean ± std`) kèm đường ngưỡng `stop_tol` và đánh dấu điểm tự dừng trung bình của 2 thuật toán.
    - *Phải:* Biểu đồ đối chiếu tại điểm tự dừng ($T_{\text{stop}}$, số calls `stimulate()`, và `TVD` / `$W_1$` hậu kiểm vs Target).

#### Thí nghiệm 3: Đo độ phức tạp thuật toán thuần (`run_fixed` 1 batch + `train`, không nhiễu dừng sớm)
- Dùng `run_fixed` (1 batch) đo **Empirical Big-$O$** theo $M$ (`time.perf_counter()`, warm-up, median 5 lần, `curve_fit`), đo pha `train` theo $N_{\mathrm{tr}}$, `cProfile` và `tracemalloc`.
- **Hình xuất ra `Report/figure/complexity_empirical_bigo.png` (2 khung):** Đồ thị log–log cho Inference $T_{\text{inf}}(M)$ (`Pure` vs `OASIS`) và Train $T_{\text{train}}(N_{\mathrm{tr}})$ kèm số mũ $\beta$.

---

## 3. Lộ trình triển khai code & cập nhật báo cáo
1. **Bước 1 (`src/metrics.py`):** Cài đặt `normalize_samples`, `normalized_w1` (1D & Sliced-$W_1$ đa chiều), và tracker `SplitHalfW1Tracker` tăng dần cho 2 nửa chẵn/lẻ.
2. **Bước 2 (`src/ABC.py` & `src/PURE_ABC.py`):** Đổi/chuẩn hóa sang `train`, `run_fixed`, `run_adaptive` (kèm alias cũ), tích hợp Split-half $W_1$ với kiểm tra theo tỷ lệ tăng mẫu và tách `eval_overhead_time`.
3. **Bước 3 (Dọn hình & chạy `Notebook/ABC_cai_tien.ipynb`):** Xóa các hình ABC cũ trong `Report/figure/`, cập nhật và chạy toàn bộ `ABC_cai_tien.ipynb` để sinh trực tiếp toàn bộ 6 hình (`abc_hmm_regimes_comparison.png`, `abc_anytime_convergence.png`, `abc_l200_posterior.png`, `abc_metrics_dashboard.png`, `abc_split_half_stopping.png`, `complexity_empirical_bigo.png`) cùng bảng chỉ số và output lưu sẵn trong notebook.
4. **Bước 4 (`Report/bao_cao/latex.tex`):** Đồng bộ phương pháp `train`/`run_fixed`/`run_adaptive`, lý thuyết Split-half $W_1$ (và Sliced-$W_1$), bảng kết quả tự dừng mới và các hình từ `../figure/`.
