# OASIS_ABC — Tăng tốc Suy diễn Bayes Xấp xỉ (ABC) bằng Bộ bao Hình học OASIS

- **Mã đề tài:** `OASIS_ABC` (Học phần *Phương pháp số cho Khoa học Dữ liệu*, `24TTH_TN`)
- **Mã nhóm:** `Nhom_03`
- **Tài liệu báo cáo:** [reports/bao_cao.pdf](reports/bao_cao.pdf) và mã nguồn LaTeX [reports/bao_cao.tex](reports/bao_cao.tex) (cấu trúc chuẩn 8 mục, mọi con số và hình ảnh truy xuất trực tiếp từ `results/`)
- **Tuyên bố phân công:** [reports/phan_cong.md](reports/phan_cong.md)

---

## 1. Thành viên & Phương án phụ trách

| Thành viên | MSSV | Phần phụ trách chính | Tệp mã nguồn / Báo cáo |
| :--- | :---: | :--- | :--- |
| **Dương Đăng Khoa** | `24110185` | Bộ bao hình học **OASIS** (Active Learning + SLSQP gradient giải tích + soft-margin `C` + Platt scaling), kiểm chứng Set Inversion 2D (`P_circle`, `P_ring`, `P_doughnut`) & ODE Lotka–Volterra | `src/OASIS.py`, `Notebook/OASIS.ipynb`, `data/README.md`, Mục 1, 2.1 |
| **Lê Thành Khánh** *(Nhóm trưởng)* | `24110028` | Tích hợp **OASIS + ABC** & đối chứng **Pure_ABCRejection** (`train`, `run_fixed`, `run_adaptive`), đo lường ($W_1$, TVD, `SplitHalfW1Tracker`), thí nghiệm $L=200$ & nghịch $L=20$, Big-$O$ + `tracemalloc`, khoảng tin cậy 95%, kiểm thử | `src/ABC.py`, `src/PURE_ABC.py`, `src/metrics.py`, `Notebook/ABC_cai_tien.ipynb`, `scripts/run_all.py`, `config.yaml`, `tests/test_core.py`, Mục 2.2–8 |

---

## 2. Cấu trúc kho mã nguồn

```text
OASIS_ABC/
├── README.md
├── requirements.txt           # Các gói Python kèm phiên bản cố định
├── config.yaml                # Tập trung toàn bộ tham số và hạt giống ngẫu nhiên
├── data/
│   └── README.md              # Nguồn gốc & giấy phép dữ liệu tổng hợp (không tải mạng)
├── src/
│   ├── OASIS.py               # Bộ bao hình học OASIS (soft-margin, SLSQP analytic grad, Platt)
│   ├── ABC.py                 # OASIS + ABC (lọc mềm + kiểm định lại, 2 chế độ fixed/adaptive)
│   ├── PURE_ABC.py            # Pure ABC Rejection đối chứng
│   ├── metrics.py             # normalize_samples, normalized_w1, SplitHalfW1Tracker
│   └── experiments.py         # Toàn bộ pipeline thí nghiệm, Big-O, cProfile, tracemalloc & xuất results/
├── Notebook/
│   ├── OASIS.ipynb            # Notebook trình bày/xem trực quan 3 bài toán 2D & Lotka-Volterra
│   └── ABC_cai_tien.ipynb     # Notebook trình bày/xem trực quan HMM L=20, L=200, Split-half W1 & Big-O
├── scripts/
│   └── run_all.py             # Điểm vào chạy toàn bộ thí nghiệm trực tiếp từ src/ theo config.yaml
├── results/                   # Tự sinh bởi scripts/run_all.py hoặc 2 notebook (CSV & PNG)
├── tests/
│   ├── conftest.py
│   └── test_core.py           # Bộ kiểm thử tối thiểu cho pytest -q
└── reports/
    ├── bao_cao.tex            # Mã nguồn LaTeX chuẩn 8 mục (truy xuất hình trực tiếp từ results/)
    ├── bao_cao.pdf            # Báo cáo PDF chuẩn 8 mục (9 trang <= 12 trang)
    └── phan_cong.md           # Tuyên bố phân công 2 thành viên
```

---

## 3. Hướng dẫn cài đặt và chạy lại toàn bộ

Yêu cầu Python 3.12+ (môi trường kiểm chứng: Python `3.12.7` trên Windows CPU). Từ thư mục gốc dự án:

```bash
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config config.yaml
```

- **Lưu ý tái lập & vai trò Notebook:** Toàn bộ hàm thực thi thí nghiệm, tính chỉ số và sinh bảng/hình đều nằm trong [src/experiments.py](src/experiments.py) và đọc tham số/seed từ [config.yaml](config.yaml); hai notebook [Notebook/OASIS.ipynb](Notebook/OASIS.ipynb) và [Notebook/ABC_cai_tien.ipynb](Notebook/ABC_cai_tien.ipynb) dùng để xem và trình bày trực quan (xóa thư mục `Notebook/` vẫn sinh lại được 100% thư mục `results/` bằng `scripts/run_all.py`).
- **Thời gian chạy đã đo:**
  - `pytest -q`: **3.31 giây** (4/4 test passed).
  - `python scripts/run_all.py --config config.yaml`: **280.81 giây** (~4.7 phút trên CPU, chạy trực tiếp từ `src/`), hoàn toàn dưới giới hạn 15 phút và **không truy cập mạng**.

---

## 4. Thư viện và phiên bản dùng cho phần thuật toán

- `numpy==2.5.4`: tính toán mảng, sinh số ngẫu nhiên theo hạt giống cố định (`np.random.default_rng`), tích phân RK4.
- `scipy==1.18.1`: tối ưu có ràng buộc `scipy.optimize.minimize(..., method="SLSQP")`, `scipy.stats.wasserstein_distance`, hồi quy `linregress`, `curve_fit`, và phân phối `t`.
- `scikit-learn==1.9.1`: `sklearn.svm.SVC` và hiệu chỉnh xác suất `sklearn.calibration.CalibratedClassifierCV(method="sigmoid", ensemble=False)`.
- `pandas==3.1.2`, `matplotlib==3.11.2`, `pyyaml==6.0.5`, `pytest==9.2.0`.

---

## 5. Kết quả chính (Từ `results/`)

### 5.1. Kiểm chứng bộ bao `OASIS` (`results/oasis_benchmarks.csv`)
| Bài toán | Train (s) | Platt Calib (s) | Accuracy | IoU | $N_{\mathrm{sv}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `P_circle` | 0.5545 | 0.0176 | 0.9927 | 0.9803 | 149 |
| `P_ring` | 19.2176 | 0.2708 | 0.9893 | 0.9405 | 1,141 |
| `P_doughnut` | 20.3946 | 0.2362 | 0.9736 | 0.8928 | 1,198 |
| `Lotka_Volterra_ODE` | 7.4994 | 0.0351 | 0.9983 | 0.9888 | 235 |

### 5.2. [Kết quả chính] Đối chiếu trên HMM dài ($L=200, \varepsilon=4, M=150{,}000$, 5 seeds — `results/bang_tong_hop_l200.csv`)

| Chỉ số đánh giá | `Pure_ABCRejection` | `OASIS + ABC (tau=0.05)` |
| :--- | ---: | ---: |
| Thời gian Train OASIS (s) | 0 | 1.727 ± 0.551 (`N_sv=25.2`) |
| Tỷ lệ lọt lọc mềm ($\alpha$) | 1.000 | 0.592 ± 0.223 |
| Thời gian Inference (s) | 4.247 | **2.808 (1.51x)** |
| Tổng thời gian Train + Inf (s) | **4.247** | 4.535 |
| Số lần gọi `stimulate()` pha Inf | 150,000 | **88,795.4 (-40.8%)** |
| Số mẫu chấp nhận cuối | 9,468.6 | 9,465.4 (**recall 99.97%**) |
| Thông lượng mẫu/giây (Inf) | 2,229.3 | **3,370.9** |
| Sai số TVD vs Target cuối | **0.0075** | 0.0086 |
| Sai số $W_1$ vs Target cuối | 0.00093 | **0.00062** |
| Lần gọi Inf đạt mốc TVD < 0.03 | 9,000 | **7,119.8** |
| Điểm hòa vốn ngoại suy $M^*$ (ứng viên) | -- | **179,961** |

- **Tự dừng Split-half $W_1$ (`stop_tol=0.0025` — `results/bang_2b_self_stop.csv`):** Dừng sau `57,429.0` lần mô phỏng (`1.844s`), thu được `5,470.4` mẫu ($\mathrm{TVD}=0.0130, W_1=0.00099$) so với `3,920.0` mẫu ($\mathrm{TVD}=0.0143, W_1=0.00132$) của Pure ABC (`1.8071s`).
- **Empirical Big-$O$ (`results/big_o_regression.csv`):** Độ dốc log–log pha Inference là $\beta = 1.0076$ ($R^2=0.99998$) cho Pure ABC và $\beta = 0.9972$ ($R^2=0.99975$) cho OASIS; pha Train OASIS đạt $\beta = 1.6664$ ($R^2=0.98114$); bộ nhớ đỉnh $50\text{k}$ ứng viên đạt `3,127.94 KB` (`results/memory_profile.csv`).

---

## 6. Hạn chế đã biết & Ghi chú tính xác định

1. **Khi miền chấp nhận rộng hoặc hàm mô phỏng quá rẻ (Thí nghiệm nghịch $L=20, \varepsilon=2$):** Với chuỗi ngắn ($P_{\text{acc}} = 35.32\%$), lọc mềm giữ gần toàn bộ miền $[0, 1]$ nên tổng thời gian của OASIS (`1.2052s`) chậm hơn Pure ABC (`0.5214s`). Ngoài ra, tuyệt đối không dùng biên cứng `predict == 1` trực tiếp vì làm bẹt phân phối ($\mathrm{TVD} = 0.3461$ tại $L=20$) hoặc trả về tập rỗng tại $L=200$.
2. **Nút thắt huấn luyện SLSQP:** Khoảng $96\%$ thời gian pha `train()` nằm ở 60 bước gọi `scipy.optimize.minimize(..., method="SLSQP")`.
3. **Tính xác định (Determinism):** Toàn bộ bộ sinh số ngẫu nhiên dùng chung hạt giống đọc từ `config.yaml`, giúp mọi cột không phải thời gian và bộ nhớ trong `results/ket_qua.csv` lặp lại giống hệt nhau giữa các lần chạy. Thời gian chạy (`thoi_gian_s`) và độ dốc Big-$O$ có thể dao động nhẹ theo tải CPU nền nên được báo cáo kèm trung bình $\pm$ độ lệch chuẩn và khoảng tin cậy $95\%$ trên 5 seeds.
