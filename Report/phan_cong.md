# Tuyên bố phân công công việc nhóm

- **Môn học:** Phương pháp số cho Khoa học Dữ liệu (`24TTH_TN`)
- **Đề tài:** `OASIS_ABC` — Tăng tốc suy diễn Bayes xấp xỉ (ABC) bằng bộ bao hình học thích nghi OASIS
- **Mã nhóm:** `Nhom_03`
- **Số thành viên:** 3

## Bảng phân công chi tiết (Theo mạch lý thuyết – thực nghiệm tích hợp – đánh giá định lượng)

| Thành viên | Tệp mã nguồn phụ trách chính | Thí nghiệm & phân tích phụ trách | Mục báo cáo phụ trách | Trọng trách khi bảo vệ (20 phút + 15 phút Q&A) |
| :--- | :--- | :--- | :--- | :--- |
| **Lê Thành Khánh** *(Nhóm trưởng)* | `src/ABC.py`, `src/PURE_ABC.py`, `scripts/run_all.py`, `config.yaml` | Thiết kế luồng 2 pha (`train`, `run_fixed`, `run_adaptive`), toàn bộ thí nghiệm đối đầu trực tiếp `Pure_ABCRejection` vs `OASIS + ABC` ($L=200, \varepsilon=4$ và thí nghiệm nghịch $L=20, \varepsilon=2$), lập Bảng quyết định | Mục 2 (tích hợp `OASIS + ABC`), Mục 5 (Bảng ưu/nhược & Kết quả chính), Mục 6 (Bảng quyết định & Thí nghiệm nghịch) | Trình bày cơ chế lọc mềm $\tau$ + kiểm định lại trong ABC, phân tích kết quả đối đầu ở hai chế độ $L=20$ vs $L=200$ và ngưỡng chuyển quyết định |
| **Lê Hoài Hậu** | `src/OASIS.py`, `Notebook/OASIS.ipynb`, `data/README.md` | Bộ bao hình học OASIS (Active Learning với `SLSQP` + RBF SVM soft-margin `C` + Platt Scaling), thí nghiệm Set Inversion 2D (`P_circle`, `P_ring`, `P_doughnut`) và hệ ODE Lotka–Volterra (RK4) | Mục 1 (Bài toán, dữ liệu, đối chứng), Mục 2 (cơ chế hình học `OASIS` & thư viện sử dụng) | Mở đầu bài trình bày: đặt vấn đề, cách lấy sự thật đối chứng (Exact HMM / 1M Target / RK4) và chứng minh OASIS bao miền chính xác |
| **Dương Đăng Khoa** | `src/metrics.py`, phần đo lường/hồi quy trong `Notebook/ABC_cai_tien.ipynb`, `tests/test_core.py` | Hệ thống thước đo ($W_1$, TVD), điều kiện tự dừng `SplitHalfW1Tracker`, tách 2 nguồn sai số, hồi quy log-log Empirical Big-$O$ (6 kích cỡ) & `tracemalloc`, dựng khoảng tin cậy 95% trên 5 seeds | Mục 3 (Độ chính xác & tách nguồn sai số), Mục 4 (Độ phức tạp & chi phí), Mục 7 (Định lượng bất định), Mục 8 (Hạn chế & cải tiến) | Chốt bài trình bày: giải thích 2 tầng sai số, tự dừng Split-half $W_1$, chênh lệch Big-$O$ lý thuyết vs thực nghiệm, khoảng tin cậy & unit test |

## Cam kết đóng góp
- Cả ba thành viên đều nắm cấu trúc kho mã nguồn, chạy kiểm chứng lại được bằng lệnh `python scripts/run_all.py --config config.yaml` và `pytest -q`, đồng thời chuẩn bị đầy đủ cho 4 câu hỏi vấn đáp chung (Mục 6.8).
