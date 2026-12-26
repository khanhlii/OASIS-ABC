# OASIS_ABC — Tăng tốc Suy diễn Bayes Xấp xỉ (ABC) bằng Bộ bao Hình học OASIS

- **Mã đề tài:** `OASIS_ABC` (Học phần *Phương pháp số cho Khoa học Dữ liệu*, `24TTH_TN`)
- **Mã nhóm:** `Nhom_03`
- **Tài liệu báo cáo:** [reports/bao_cao.tex](reports/bao_cao.tex) (cấu trúc chuẩn 8 mục, $\le 12$ trang, mọi con số và hình ảnh truy xuất trực tiếp từ `results/`)
- **Tuyên bố phân công:** [report/phan_cong.md](report/phan_cong.md)

---

## 1. Thành viên & Phương án phụ trách

| Thành viên | Phần phụ trách chính | Tệp mã nguồn / Báo cáo |
| :--- | :--- | :--- |
| **Lê Thành Khánh** *(Nhóm trưởng)* | Luồng so sánh `Pure_ABCRejection` vs `OASIS + ABC` (`train`, `run_fixed`, `run_adaptive`), thí nghiệm $L=200$ & thí nghiệm nghịch $L=20$, bảng quyết định | `src/ABC.py`, `src/PURE_ABC.py`, `scripts/run_all.py`, `config.yaml`, Mục 2, 5, 6 |
| **Lê Hoài Hậu** | Bộ bao hình học `OASIS` (Active Learning + SLSQP + RBF-SVM soft-margin `C` + Platt scaling), kiểm chứng 2D Set Inversion & ODE Lotka–Volterra | `src/OASIS.py`, `Notebook/OASIS.ipynb`, `data/README.md`, Mục 1, 2 |
| **Dương Đăng Khoa** | Hệ thống đo lường ($W_1$, TVD, `SplitHalfW1Tracker`), tách 2 tầng sai số, hồi quy Empirical Big-$O$ + `tracemalloc`, khoảng tin cậy 95%, kiểm thử | `src/metrics.py`, `Notebook/ABC_cai_tien.ipynb`, `tests/test_core.py`, Mục 3, 4, 7, 8 |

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
│   └── metrics.py             # normalize_samples, normalized_w1, SplitHalfW1Tracker
├── Notebook/
│   ├── OASIS.ipynb            # 3 bài toán 2D Set Inversion + ODE Lotka-Volterra
│   └── ABC_cai_tien.ipynb     # HMM L=20, L=200 (5 seeds), Split-half W1, Big-O, cProfile, RAM
├── scripts/
│   └── run_all.py             # Điểm vào chạy tuần tự 2 notebook theo config.yaml
├── results/                   # Tự sinh bởi scripts/run_all.py hoặc 2 notebook (CSV & PNG)
├── tests/
│   ├── conftest.py
│   └── test_core.py           # Bộ kiểm thử tối thiểu cho pytest -q
├── report/
│   └── phan_cong.md           # Tuyên bố phân công 3 thành viên
└── reports/
    └── bao_cao.tex            # Mã nguồn LaTeX báo cáo chuẩn 8 mục (<= 12 trang)
```

---

## 3. Hướng dẫn cài đặt và chạy lại toàn bộ

Yêu cầu Python 3.12+ (môi trường kiểm chứng: Python `3.12.7` trên Windows CPU). Từ thư mục gốc dự án:

```bash
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config config.yaml
```

- **Hoặc chạy trực tiếp bằng tay:** Mở và *Run All* lần lượt [Notebook/OASIS.ipynb](Notebook/OASIS.ipynb) rồi [Notebook/ABC_cai_tien.ipynb](Notebook/ABC_cai_tien.ipynb). Cả hai notebook đều tự động đọc tham số từ [config.yaml](config.yaml) và ghi toàn bộ bảng `.csv` (gồm `results/ket_qua.csv` chuẩn 7 cột) cùng ảnh `.png` vào `results/` (và đồng bộ hình sang `Report/figure/`).
- **Thời gian chạy đã đo:**
  - `pytest -q`: **3.52 giây** (4/4 test passed).
  - `python scripts/run_all.py --config config.yaml`: **289.27 giây** (~4.8 phút trên CPU: `OASIS.ipynb` hết `63.41s`, `ABC_cai_tien.ipynb` hết `225.74s`), hoàn toàn dưới giới hạn 15 phút và **không truy cập mạng**.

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
| `P_circle` | 0.5942 | 0.0187 | 0.9927 | 0.9803 | 149 |
| `P_ring` | 19.4680 | 0.2190 | 0.9893 | 0.9405 | 1,141 |
| `P_doughnut` | 19.8647 | 0.2350 | 0.9736 | 0.8928 | 1,198 |
| `Lotka_Volterra_ODE` | 7.6364 | 0.0383 | 0.9983 | 0.9888 | 235 |

### 5.2. Đối chiếu chính trên HMM dài ($L=200, \varepsilon=4, M=150{,}000$, 5 seeds — `results/bang_tong_hop_l200.csv`)
- **Giảm chi phí mô phỏng:** OASIS lọc mềm ($\tau=0.05$) giữ $\alpha = 0.592 \pm 0.223$, giảm **$40.8\%$** số lần gọi `stimulate()` pha suy luận (`88,795.4` vs `150,000`).
- **Tăng tốc pha Inference:** Giảm thời gian suy luận từ `4.299s` xuống `2.808s` (**$1.53\times$**), tăng thông lượng từ `2,202.5` lên `3,371.4` mẫu/giây, với tổng thời gian `Train + Inf = 4.527s` (điểm hòa vốn ngoại suy $M^* \approx 172{,}940$ ứng viên).
- **Bảo toàn hậu nghiệm:** Độ phủ mẫu chấp nhận đạt **$99.97\%$** (`9,465.4` vs `9,468.6`), sai số so với Target ABC đạt $\mathrm{TVD} = 0.0086$ và $W_1 = 0.00062$ (thấp hơn `0.00093` của Pure ABC).
- **Tự dừng Split-half $W_1$ (`stop_tol=0.0025` — `results/bang_2b_self_stop.csv`):** Dừng sau `57,429.0` lần mô phỏng (`1.8407s`), thu được `5,470.4` mẫu ($\mathrm{TVD}=0.0130, W_1=0.00099$) so với `3,920.0` mẫu ($\mathrm{TVD}=0.0143, W_1=0.00132$) của Pure ABC.
- **Empirical Big-$O$ (`results/big_o_regression.csv`):** Độ dốc log–log pha Inference là $\beta = 0.9943$ ($R^2=0.99993$) cho Pure ABC và $\beta = 0.9886$ ($R^2=0.99990$) cho OASIS; pha Train OASIS đạt $\beta = 1.6575$ ($R^2=0.98238$); bộ nhớ đỉnh $50\text{k}$ ứng viên đạt `3,127.67 KB` (`results/memory_profile.csv`).

---

## 6. Hạn chế đã biết & Ghi chú tính xác định

1. **Khi miền chấp nhận rộng hoặc hàm mô phỏng quá rẻ (Thí nghiệm nghịch $L=20, \varepsilon=2$):** Với chuỗi ngắn ($P_{\text{acc}} = 35.32\%$), lọc mềm giữ gần toàn bộ miền $[0, 1]$ nên tổng thời gian của OASIS (`1.2102s`) chậm hơn Pure ABC (`0.4971s`). Ngoài ra, tuyệt đối không dùng biên cứng `predict == 1` trực tiếp vì làm bẹt phân phối ($\mathrm{TVD} = 0.3461$ tại $L=20$) hoặc trả về tập rỗng tại $L=200$.
2. **Nút thắt huấn luyện SLSQP:** Khoảng $96\%$ thời gian pha `train()` nằm ở 60 bước gọi `scipy.optimize.minimize(..., method="SLSQP")`.
3. **Tính xác định (Determinism):** Toàn bộ bộ sinh số ngẫu nhiên dùng chung hạt giống đọc từ `config.yaml`, giúp mọi cột không phải thời gian và bộ nhớ trong `results/ket_qua.csv` lặp lại giống hệt nhau giữa các lần chạy. Thời gian chạy (`thoi_gian_s`) và độ dốc Big-$O$ có thể dao động nhẹ theo tải CPU nền nên được báo cáo kèm trung bình $\pm$ độ lệch chuẩn và khoảng tin cậy $95\%$ trên 5 seeds.
