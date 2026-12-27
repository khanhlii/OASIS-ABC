# Tuyên bố phân công công việc nhóm

- **Môn học:** Phương pháp số cho Khoa học Dữ liệu (`24TTH_TN`)
- **Đề tài:** `OASIS_ABC` — Tăng tốc suy diễn Bayes xấp xỉ (ABC) bằng bộ bao hình học thích nghi OASIS
- **Mã nhóm:** `Nhom_03`
- **Số thành viên:** 2

## Bảng phân công chi tiết (Cân bằng 2 thành viên)

| Thành viên | Tệp mã nguồn phụ trách chính | Thí nghiệm & phân tích phụ trách | Mục báo cáo phụ trách | Trọng trách khi bảo vệ (20 phút + 15 phút Q&A) |
| :--- | :--- | :--- | :--- | :--- |
| **Lê Thành Khánh** *(Nhóm trưởng)* | `src/OASIS.py`, `src/ABC.py`, `src/PURE_ABC.py`, `Notebook/OASIS.ipynb`, `scripts/run_all.py`, `config.yaml` | Thiết kế bộ bao `OASIS` (Active Learning `SLSQP` + RBF-SVM soft-margin `C` + Platt Scaling) và tích hợp luồng 2 pha `OASIS + ABC` vs `Pure_ABC`; chạy các bài toán 2D, Lotka–Volterra, đối đầu $L=200, \varepsilon=4$ & thí nghiệm nghịch $L=20, \varepsilon=2$; lập Bảng quyết định | Mục 1 (Bài toán, đối chứng), Mục 2 (Các phương án số học), Mục 5 (Ưu/nhược & Kết quả chính), Mục 6 (Bảng quyết định & Thí nghiệm nghịch) | Mở đầu bài trình bày: đặt vấn đề, cách vận hành `OASIS` + lọc mềm $\tau$ trong ABC, đối chiếu trực tiếp $L=20$ vs $L=200$ và ngưỡng chuyển quyết định |
| **Dương Đăng Khoa** | `src/metrics.py`, phần đo lường/hồi quy trong `Notebook/ABC_cai_tien.ipynb`, `tests/test_core.py`, `data/README.md` | Hệ thống đo lường ($W_1$, Sliced-$W_1$, TVD), điều kiện tự dừng `SplitHalfW1Tracker`, tách 2 tầng sai số, hồi quy $\log$--$\log$ Empirical Big-$O$ (6 kích cỡ) + `cProfile` + `tracemalloc`, dựng khoảng tin cậy 95% trên 5 seeds và viết unit test | Mục 3 (Độ chính xác & tách nguồn sai số), Mục 4 (Độ phức tạp & chi phí), Mục 7 (Định lượng bất định), Mục 8 (Hạn chế & cải tiến) | Chốt bài trình bày: giải thích 2 tầng sai số, cơ chế tự dừng Split-half $W_1$, chênh lệch Big-$O$ lý thuyết vs thực nghiệm, khoảng tin cậy 95% & kiểm thử |

## Cam kết đóng góp
- Cả hai thành viên đều nắm toàn bộ cấu trúc kho mã nguồn, có thể tái lập toàn bộ kết quả bằng lệnh `python scripts/run_all.py --config config.yaml` và `pytest -q`, đồng thời trả lời đầy đủ cả 4 câu hỏi vấn đáp chung (Mục 6.8).
