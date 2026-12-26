# OASIS_ABC — Tăng tốc Approximate Bayesian Computation bằng Active Learning SVM

Dự án nghiên cứu và triển khai việc kết hợp khung học chủ động **OASIS** (*Optimization-based Active learning for Set Inversion with Support vector machine*) vào thuật toán **ABC Rejection** (*Approximate Bayesian Computation*), nhằm lọc nhanh vùng tham số vô vọng trước khi chạy mô phỏng tốn kém, đồng thời bảo toàn đúng phân phối hậu nghiệm mục tiêu.

---

## 1. Điểm nổi bật của dự án

- **Xử lý đúng bản chất nhiễu nhãn ngẫu nhiên trong ABC:** Lõi `OASIS` ([src/OASIS.py](src/OASIS.py)) hỗ trợ tham số soft-margin `C` cấu hình được, tối ưu ràng buộc RBF-SVM cho `SLSQP` bằng gradient giải tích (giảm thời gian huấn luyện trên HMM từ ~`39.3s` xuống ~`1.8s`), và hiệu chỉnh xác suất một lần sau vòng lặp bằng **Platt scaling** (`CalibratedClassifierCV`).
- **Bảo toàn phân phối hậu nghiệm nhờ Lọc mềm + Kiểm định lại:** Không dùng biên cứng (`predict == 1`) vì làm bẹt phân phối thành phân phối đều hoặc sụp đổ về tập rỗng. `ABC` ([src/ABC.py](src/ABC.py)) lọc ứng viên theo xác suất hiệu chỉnh $\hat{p}(\theta) \ge \tau$ rồi kiểm định lại bằng `rho(theta)` để giữ nguyên mật độ hậu nghiệm thật.
- **Kiến trúc tách pha rõ ràng (`train` / `run_fixed` / `run_adaptive`):**
  - `ABC.train(...)`: pha offline huấn luyện `OASIS`.
  - `run_fixed(...)`: chạy 1 batch cố định `n_samples` ứng viên (phục vụ fixed-budget và đo Empirical Big-$O$ sạch không nhiễu).
  - `run_adaptive(...)`: chạy theo batch liên tục, tích hợp cơ chế tự dừng **Split-half $W_1$** ([src/metrics.py](src/metrics.py)) hỗ trợ cả 1D ($W_1$) lẫn đa chiều (**Sliced Wasserstein-1**).
- **Đầy đủ thực nghiệm & báo cáo LaTeX:** Đối chiếu hai tầng sai số (`TVD`, `$W_1$`), hội tụ thời gian thực qua 5 seeds, phân tích điểm hòa vốn, đo Empirical Big-$O$ (`time.perf_counter()` + `scipy.optimize.curve_fit`), `cProfile` và `tracemalloc`.

---

## 2. Cấu trúc thư mục

```text
OASIS_ABC/
├── src/
│   ├── OASIS.py           # Thuật toán OASIS (RBF-SVM + SLSQP + Platt scaling)
│   ├── ABC.py             # Thuật toán OASIS + ABC (train, run_fixed, run_adaptive)
│   ├── PURE_ABC.py        # Baseline Pure_ABCRejection (run_fixed, run_adaptive)
│   └── metrics.py         # Chuẩn hóa [0,1]^d, Normalized W1 / Sliced-W1 & SplitHalfW1Tracker
├── Notebook/
│   ├── OASIS.ipynb        # Thí nghiệm Set Inversion 2D (Circle, Ring, Doughnut) & Lotka–Volterra
│   └── ABC_cai_tien.ipynb # Thí nghiệm đối chiếu, hội tụ thời gian thực, Split-half W1 & Big-O
├── Report/
│   ├── bao_cao/           # Báo cáo khoa học PDF (OASIS_ABC.pdf) và mã nguồn LaTeX (bao_cao.tex)
│   └── figure/            # 10 biểu đồ PNG được sinh trực tiếp từ 2 notebook
├── reference/             # Bài báo gốc OASIS (2105.15024v1.pdf) & ABC (Sunnåker et al., 2013)
├── requirements.txt       # Danh sách gói phụ thuộc Python
└── nhap.py                # Bản thử nghiệm prototype ban đầu
```

---

## 3. Cài đặt môi trường

Yêu cầu Python 3.10+ (dự án phát triển và kiểm thử trên Python 3.12).

```bash
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install -r requirements.txt
pip install pandas
```

---

## 4. Hướng dẫn sử dụng nhanh

### 4.1. Chạy tách pha `train` $\rightarrow$ `run_fixed` / `run_adaptive`

```python
from src.ABC import ABC
from src.PURE_ABC import Pure_ABCRejection

obs_str = "AAAABAABBAAAAAABAAAA"

# 1. Khởi tạo và huấn luyện bộ lọc OASIS (pha offline)
abc = ABC(
    input_dim=1,
    low_in=[0.0],
    high_in=[1.0],
    low_out=0,
    high_out=2,
    observed_data=obs_str,
    length_of_stimulate=40,
    gamma=0.8,
    seed=42,
)
abc.train(n_extra=120, C=0.5, oasis_gamma=2.0)

# 2A. Chạy 1 batch cố định (fixed-budget / đo Big-O sạch)
accepted_fixed, model = abc.run_fixed(n_samples=20_000, tau=0.05)

# 2B. Hoặc chạy theo batch tự dừng bằng Split-half W1
accepted_adapt, history = abc.run_adaptive(
    max_samples=150_000,
    batch_size=3_000,
    tau=0.05,
    stop_tol=0.0025,
    patience=2,
    min_accepted=500,
)

# 3. Đối chiếu với Pure ABC Rejection
pure = Pure_ABCRejection(
    input_dim=1, low_in=[0.0], high_in=[1.0],
    low_out=0, high_out=2, observed_data=obs_str, gamma=0.8, seed=42,
)
accepted_pure = pure.run_fixed(n_samples=20_000)
```

### 4.2. Chạy Notebook và sinh lại toàn bộ hình ảnh

1. Mở và chạy toàn bộ [Notebook/OASIS.ipynb](Notebook/OASIS.ipynb) để kiểm chứng 3 tập 2D (`P_circle`, `P_ring`, `P_doughnut`) và hệ phương trình vi phân **Lotka–Volterra** (sinh 4 hình vào `Report/figure/`).
2. Mở và chạy toàn bộ [Notebook/ABC_cai_tien.ipynb](Notebook/ABC_cai_tien.ipynb) để chạy các thí nghiệm HMM ($L=20$ và $L=200$), tự dừng Split-half $W_1$, đo Empirical Big-$O$, `cProfile`, `tracemalloc` (sinh 6 hình vào `Report/figure/`).

### 4.3. Báo cáo khoa học (PDF & LaTeX)

Bản báo cáo PDF hoàn chỉnh được đặt tại [Report/bao_cao/OASIS_ABC.pdf](Report/bao_cao/OASIS_ABC.pdf) cùng với tệp nguồn [bao_cao.tex](Report/bao_cao/bao_cao.tex) (nhúng trực tiếp ảnh từ `../figure/`). Nếu chỉnh sửa nội dung LaTeX, bạn có thể biên dịch lại bằng `pdflatex` (hoặc trên Overleaf):

```bash
cd Report/bao_cao
pdflatex bao_cao.tex
pdflatex bao_cao.tex
```

---

## 5. Tóm tắt kết quả chính (trên mô hình HMM, $L=200, \varepsilon=4$, trung bình 5 seeds)

| Chỉ số | `Pure_ABCRejection` | `OASIS + ABC` ($\tau=0.05$) |
|---|---:|---:|
| Thời gian Train OASIS (s) | $0$ | $1.804 \pm 0.561$ ($N_{\mathrm{sv}} = 25.2$) |
| Thời gian Inference ($M=150{,}000$) | $4.491\text{ s}$ | **$2.972\text{ s}$ (nhanh hơn $1.51\times$)** |
| Số lần gọi `stimulate()` pha Inf | $150{,}000$ | **$88{,}795.4$ (giảm $40.8\%$)** |
| Số mẫu chấp nhận cuối | $9{,}468.6$ | $9{,}465.4$ (**recall $99.97\%$**) |
| Thông lượng (mẫu/giây, Inf) | $2{,}108.3$ | **$3{,}184.4$** |
| Tự dừng Split-half $W_1$ (`tol=0.0025`) | $61{,}800$ calls / $3{,}920$ mẫu (`TVD=0.0143`) | **$57{,}429$ calls / $5{,}470.4$ mẫu (`TVD=0.0130`)** |
