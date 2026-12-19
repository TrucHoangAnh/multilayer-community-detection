# Phát hiện cộng đồng trên mạng xã hội đa lớp

Mã nguồn, dữ liệu và kết quả thực nghiệm cho đề tài môn **Phân tích Mạng Xã hội (SNA)**, cao học Công nghệ thông tin (Nhóm 8). Phiên bản hiện tại: **V7** (19/12/2026).

Thuật toán cơ sở: A. Santra et al., "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, 1144793, 2023.

Nội dung đề tài:

- **CE-AND, CE-OR** cài đặt theo Algorithm 5 và 6 của bài báo trên. Cạnh nội của lớp *l* là cạnh có mặt ở lớp *l* **và** hai đầu cùng cộng đồng trong phân hoạch của chính lớp *l*.
- **CE-OR-B** là cải tiến chính của nhóm: đưa cạnh cầu trở lại đồ thị meta của CE-OR với trọng số w(A, B) = |E_AB| + β·|B_AB|, kèm khuyên w(A, A) = số cạnh bên trong nút meta; β ∈ {0; 0,25; 0,5; 0,75; 1} chọn theo modularity trên mạng OR (không dùng nhãn). Khi β = 0 và tắt khuyên, CE-OR-B trùng CE-OR.
- **WL-Merge** (gộp các lớp có trọng số) được giữ lại làm phương pháp đối chứng, không phải đề xuất chính.

## Nội dung kho

| Thư mục / tệp | Nội dung |
|---|---|
| `src/decoupling.py` | CE-AND, CE-OR, CE-OR-B (tham số `beta`, `loops`) |
| `src/exp_v7.py` | Thí nghiệm E6–E9 của V7 |
| `src/run.py` | WL-Merge, C-SG-OR/AND, modularity đa lớp; thí nghiệm E1–E5 |
| `src/kiem_thu_decoupling.py` | Kiểm thử: cặp 2–21 của AUCS, β = 0 trùng CE-OR, tổng trọng số khi β = 1 |
| `src/exp_group.py` | Hàm dùng chung cho E6–E9 (chế độ `all` cũ không còn dùng) |
| `src/convert_data.py` | Tách dữ liệu multiplex thành từng lớp, tạo tệp nhãn Lazega |
| `src/make_figures.py` | Vẽ các hình E2–E5 từ `results/results.json` |
| `data/AUCS/`, `data/Lazega/` | Dữ liệu gốc (CoMuNeLab) và các tệp từng lớp |
| `results/results.json` | Kết quả E1–E5 |
| `results/v7_e6.json` … `v7_e9.json`, `v7_lambda_split.json` | Kết quả E6–E9 và chọn λ của V7 |
| `results/log_*.txt` | Nhật ký các lần chạy V7 |
| `results/multinet_lan_chay_truoc.json` | Kết quả 7 baseline multinet (lần chạy trước, xem lưu ý bên dưới) |
| `figs/` | Các hình đã vẽ |
| `tai-lieu/` | Bài báo cơ sở (bản PDF, giấy phép CC BY) |
| `DATA_LICENSE.md` | Giấy phép và nguồn trích dẫn của dữ liệu |

## Thay đổi của V7 so với bản trước

- `decoupling.py`: cạnh nội xét trong **cùng một lớp**. Bản trước ghép "có cạnh" của lớp này với "cùng cộng đồng" của lớp khác (AUCS, hạt giống 0: đúng là 274 cạnh nội, bản cũ cho 288). Cạnh cầu là cạnh OR không là cạnh nội ở lớp nào. Tham số `loops` bật/tắt khuyên độc lập với β (mặc định bật khi β > 0).
- `exp_v7.py`: E6 thêm bốn cấu hình β × khuyên; E7 mở rộng xác suất cạnh ngoài đến 0,03, kiểm định Wilcoxon ghép cặp với hiệu chỉnh Holm; E8 dùng 10 mẫu nhiễu × 5 hạt giống cho mọi lớp; E9 đo 10 lần, báo cáo trung vị và khoảng tứ phân vị.
- Toàn bộ E1–E9 được chạy lại trên cùng một máy. Các tệp `results_group.json`, `results_C.json` của bản trước dùng cách đếm cạnh nội sai nên đã được gỡ khỏi kho.

## Nguồn gốc của mã

Mã trong `src/` được viết mới cho đề tài, không sao chép từ mã nguồn của bài báo gốc.

| Thành phần | Nguồn |
|---|---|
| Louvain (thuật toán đơn lớp) | Thư viện NetworkX |
| Omega index | Công thức của bài báo gốc, tự cài đặt |
| C-SG-OR, C-SG-AND | Theo định nghĩa phép OR/AND giữa các lớp của bài báo gốc |
| CE-AND, CE-OR | Theo Algorithm 5 và 6 của bài báo gốc, tự cài đặt |
| CE-OR-B | Cải tiến của đề tài |
| Modularity đa lớp | Dạng của Mucha et al., *Science*, 2010; tự cài đặt Louvain tổng quát |
| WL-Merge | Đề xuất của đề tài, dùng làm phương pháp đối chứng |
| Mô hình nhiễu (E3, E8), lấy mẫu lại cạnh (E4) | Thiết kế của đề tài |
| Kiểm định Wilcoxon | Thư viện SciPy |
| Baseline multinet (glouvain, Infomap đa lớp, ABACUS, clique percolation, flat_ec, flat_nw, MDLP) | Gói `uunet` (multinet), chỉ dùng để so sánh trong E6 |

## Các thí nghiệm

- E1: độ chính xác trên Lazega so với nhãn văn phòng và lĩnh vực (nhãn là thuộc tính nút, không phải phân hoạch chuẩn); AUCS chưa có nhãn nên chỉ báo cáo modularity trung bình các lớp Q̄.
- E2: ảnh hưởng của λ (WL-Merge). E3: chịu nhiễu của WL-Merge. E4: độ ổn định khi lấy mẫu lại 90% cạnh. E5: trọng số các lớp.
- E6: so sánh C-SG-AND/OR, CE-AND, CE-OR (w_a, w_f), CE-OR-B và bốn cấu hình β × khuyên; độ đồng thuận với mạng hợp thành.
- E7: mạng tổng hợp 2 lớp, tăng dần tỉ lệ cạnh cầu (16,0% đến 72,8%), đo NMI với nhãn sinh.
- E8: thay lần lượt từng lớp bằng cạnh ngẫu nhiên (p = 0,3; 0,7; 1).
- E9: thời gian toàn bộ quy trình theo số nút (500 đến 4000).

Mỗi cấu hình của nhóm chạy 20 lần với hạt giống 0–19; E7 dùng 20 mạng sinh; baseline multinet chạy 5 lần.

## Cách chạy lại

Cần Python 3.10 trở lên. Chạy các lệnh từ thư mục gốc của kho.

```bash
pip install -r requirements.txt
python src/convert_data.py --src data --dst data   # chỉ cần chạy một lần

PYTHONHASHSEED=0 python src/run.py                 # E1–E5 -> results/results.json (khoảng 1 phút)
python src/make_figures.py                         # hình E2–E5 -> figs/
PYTHONHASHSEED=0 python src/exp_v7.py all          # E6–E9 -> results/v7_e*.json (khoảng 12 phút)
python src/kiem_thu_decoupling.py                  # kiểm thử
```

Môi trường đã dùng: Python 3.13, NetworkX 3.7, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, Linux x86_64. Với hạt giống cố định, kết quả chạy lại trùng với các tệp trong `results/` (trừ thời gian chạy, phụ thuộc máy).

**Lưu ý về baseline multinet.** Gói `uunet` không cài được trong môi trường chạy lại V7, nên kết quả 7 baseline multinet lấy từ lần chạy trước trên máy khác (Python 3.12, có `uunet`), lưu trong `results/multinet_lan_chay_truoc.json`. Các baseline này không dùng mã CE nên không bị ảnh hưởng bởi việc sửa điều kiện cạnh nội. Khi cài `uunet` lỗi do cmake, đặt `CMAKE_POLICY_VERSION_MINIMUM=3.5` trước lệnh `pip install uunet`.

## Kết quả chính (V7)

- **E6, dữ liệu thật:** CE-OR-B gần C-SG-OR hơn CE-OR. Độ đồng thuận với C-SG-OR tăng từ 0,951 lên 0,997 (Lazega) và từ 0,893 lên 0,972 (AUCS). NMI văn phòng trên Lazega: CE-OR-B 0,583 (bằng C-SG-OR), CE-OR 0,530. Cần cả cạnh cầu lẫn khuyên: trên Lazega, β = 1 mà tắt khuyên chỉ đạt 0,821.
- **E7, mạng tổng hợp:** CE-OR-B hơn CE-OR có ý nghĩa từ khoảng 58% cạnh cầu (p Holm ≤ 0,016); ở 68,8% cạnh cầu CE-OR còn 0,665, CE-OR-B 0,972. CE-OR-B không vượt C-SG-OR; ở 72,8% C-SG-OR cao hơn (0,926 so với 0,881; p Holm = 0,037).
- **E8, nhiễu:** nhiễu nhẹ (p = 0,3) trên Lazega CE-OR-B giữ kết quả tốt nhất (0,963); khi thay toàn bộ một lớp, CE-OR bền nhất (0,888 trên Lazega, 0,872 trên AUCS).
- **E9, thời gian:** ở n = 4000, CE-OR-B mất 4,87 s, chậm hơn C-SG-OR (0,55 s) khoảng 8,8 lần vì phải thử 5 giá trị β.
- **WL-Merge (E1–E5):** khi dữ liệu sạch không tốt hơn gộp đều, C-SG-OR và modularity đa lớp; trọng số lớp nhiễu giảm đúng thiết kế nhưng không cho lợi thế nhất quán.
- **Hạn chế:** chỉ hai bộ dữ liệu nhỏ; nhãn Lazega là thuộc tính nút; AUCS chưa có nhãn; chỉ dùng Louvain (bài gốc dùng Infomap); E7 dùng mạng tổng hợp hai lớp.

## Dữ liệu và giấy phép

Hai bộ dữ liệu gốc lấy nguyên vẹn từ kho CoMuNeLab, theo giấy phép ODbL 1.0 (xem `DATA_LICENSE.md`). Các tệp từng lớp trong `data/AUCS/` và `data/Lazega/` là bản tách ra từ dữ liệu gốc. Khi dùng lại, hãy trích dẫn theo hướng dẫn trong kho gốc.

## Tài liệu tham khảo

A. Santra, F. A. Irany, K. Madduri, S. Chakravarthy, and S. Bhowmick, "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, Art. no. 1144793, 2023, doi: 10.3389/fdata.2023.1144793. Bản PDF trong `tai-lieu/` được đăng lại theo giấy phép Creative Commons Attribution (CC BY) của tạp chí.
