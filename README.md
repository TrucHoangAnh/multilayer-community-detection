# Phát hiện cộng đồng trên mạng xã hội đa lớp

Mã nguồn, dữ liệu và kết quả thực nghiệm cho đề tài môn **Phân tích Mạng Xã hội (SNA)**, cao học Công nghệ thông tin (Nhóm 8).

Thuật toán cơ sở: A. Santra et al., "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, 1144793, 2023.

Nội dung đề tài:

- **CE-AND, CE-OR** cài đặt theo Algorithm 5 và 6 của bài báo trên. CE-AND lấy các thành phần liên thông của giao các cạnh nội bộ cộng đồng ở mọi lớp làm siêu cộng đồng. CE-OR dựng đồ thị siêu cộng đồng từ các cạnh nội bộ cộng đồng của mạng OR, bỏ cạnh cầu nối, rồi chạy Louvain trên đồ thị đó.
- **CE-OR-B** là cải tiến chính của nhóm: bổ sung trọng số cầu nối β vào đồ thị siêu cộng đồng của CE-OR, β chọn theo modularity trên mạng OR (không dùng nhãn). Khi β = 0, CE-OR-B trở thành CE-OR.
- **WL-Merge** (gộp các lớp có trọng số) được giữ lại làm phương pháp đối chứng (baseline), không phải đề xuất chính.

## Nội dung kho

| Thư mục / tệp | Nội dung |
|---|---|
| `src/run.py` | WL-Merge, C-SG-OR/AND, modularity đa lớp; thí nghiệm E1–E5 |
| `src/decoupling.py` | CE-AND (Algorithm 5), CE-OR (Algorithm 6), CE-OR-B |
| `src/exp_group.py` | Thí nghiệm E6–E9: so sánh nhóm phương pháp, lan truyền cạnh cầu nối, nhiễu, thời gian chạy, chọn λ, WL-Merge có độ phủ |
| `src/convert_data.py` | Tách dữ liệu multiplex thành từng lớp, tạo tệp nhãn Lazega |
| `src/make_figures.py` | Vẽ các hình của Mục 5 từ `results/results.json` |
| `data/AUCS/`, `data/Lazega/` | Dữ liệu gốc (CoMuNeLab) và các tệp từng lớp do `convert_data.py` tạo |
| `results/results.json` | Kết quả E1–E5 (do `run.py` ghi) |
| `results/results_group.json`, `results/results_C.json` | Kết quả E6–E9 (do `exp_group.py all` ghi) |
| `figs/` | Các hình đã vẽ |
| `tai-lieu/` | Bài báo cơ sở (bản PDF, giấy phép CC BY) |
| `DATA_LICENSE.md` | Giấy phép và nguồn trích dẫn của dữ liệu |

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
| Baseline multinet (glouvain, Infomap đa lớp, ABACUS, clique percolation, flat_ec, flat_nw, MDLP) | Gói `uunet` (multinet), tùy chọn; chỉ dùng để so sánh trong E6 |

## Các thí nghiệm

- E1: độ chính xác. Lazega so với nhãn văn phòng và lĩnh vực hành nghề (nhãn là thuộc tính nút, không phải phân hoạch chuẩn); AUCS chưa có nhãn nên chỉ báo cáo modularity trung bình các lớp.
- E2: ảnh hưởng của λ.
- E3: chịu nhiễu khi thay một tỉ lệ cạnh của một lớp bằng cạnh ngẫu nhiên. Trên AUCS, kết quả có nhiễu được so với kết quả không nhiễu của cùng phương pháp, cùng hạt giống.
- E4: độ ổn định khi lấy mẫu lại 90% cạnh.
- E5: phân tích trọng số các lớp.
- E6–E9 (trong `exp_group.py`): so sánh C-SG-AND/OR, CE-AND, CE-OR, CE-OR-B, WL-Merge; cạnh cầu nối (E7); nhiễu một lớp (E8); thời gian chạy theo kích thước (E9).

Mỗi cấu hình của nhóm chạy 20 lần với hạt giống 0–19. Các baseline multinet chạy 5 lần.

## Cách chạy lại

Cần Python 3.10 trở lên. Chạy các lệnh từ thư mục gốc của kho.

```bash
pip install -r requirements.txt

# E1-E5 (khoảng 1 phút), ghi results/results.json
python src/run.py
python src/make_figures.py          # ghi các hình vào figs/

# E6-E9 (khoảng 2 phút), ghi results/results_group.json và results/results_C.json
python src/convert_data.py --src data --dst data     # chỉ cần chạy một lần
python src/exp_group.py all --data data --results results
```

Chạy riêng từng thí nghiệm của `exp_group.py` (xem `python src/exp_group.py -h`):

```bash
python src/exp_group.py ce --layers data/Lazega/Lazega_layer1_advice.txt data/Lazega/Lazega_layer2_friendship.txt data/Lazega/Lazega_layer3_co-work.txt --labels data/Lazega/Lazega_labels_office.txt
python src/exp_group.py time --ns 500 1000 2000 4000
python src/exp_group.py bridge
```

**Lưu ý về baseline multinet.** Gói `uunet` là tùy chọn. Nếu chưa cài, `exp_group.py all` vẫn chạy nhưng bỏ qua 7 baseline multinet, nên tệp `results_C.json` mới ghi sẽ không có các mục `multinet:*`. Để không ghi đè kết quả đã công bố, hãy chạy với thư mục đích khác, ví dụ `--results results_moi`. Khi cài `uunet` lỗi do cmake, đặt `CMAKE_POLICY_VERSION_MINIMUM=3.5` trước lệnh `pip install uunet`.

**Kiểm tra lại kết quả.** Chạy lại với Python 3.13, NetworkX 3.7, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1 (không cài `uunet`) cho kết quả trùng với `results/results.json`, `results/results_group.json` và với `results/results_C.json` (trừ các mục `multinet:*` và thời gian chạy). Các mục `multinet:*` trong `results_C.json` được chạy trên Python 3.12 có cài `uunet`. Thời gian chạy phụ thuộc máy nên chỉ so sánh tương đối giữa các phương pháp.

## Kết quả chính

- Khi dữ liệu sạch, WL-Merge không tốt hơn gộp đều, C-SG-OR và modularity đa lớp.
- Trên dữ liệu thật, CE-OR-B ngang C-SG-OR và không vượt qua C-SG-OR. Với nhãn văn phòng của Lazega, CE-OR-B và C-SG-OR cùng đạt NMI 0,583, còn CE-OR gốc đạt 0,526. Độ đồng thuận với C-SG-OR tăng từ 0,923 lên 0,997 (Lazega) và từ 0,898 lên 0,974 (AUCS).
- Trên mạng tổng hợp có nhiều cạnh cầu nối (E7), CE-OR-B tốt hơn CE-OR và nhỉnh hơn C-SG-OR: với xác suất cạnh ngoài 0,02, NMI với nhãn thật là 0,995 (CE-OR-B), 0,986 (C-SG-OR) và 0,951 (CE-OR).
- Khi một lớp bị thay hoàn toàn bằng cạnh ngẫu nhiên (E8, Lazega), CE-OR-B đạt NMI văn phòng 0,517, cao hơn C-SG-OR (0,469); CE-OR đạt 0,544.
- Trọng số của lớp bị nhiễu giảm đúng như thiết kế của WL-Merge, nhưng không đủ để cho thấy lợi thế về độ chịu nhiễu.
- Chi phí: CE-OR-B chậm hơn C-SG-OR khoảng 5–6 lần (E9, n = 4000: 4,32 s so với 0,69 s) vì phải thử nhiều giá trị β.
- Các hạn chế: chỉ có hai bộ dữ liệu nhỏ; nhãn của Lazega là thuộc tính nút, không phải phân hoạch chuẩn; AUCS chưa có nhãn; E7 dùng mạng tổng hợp hai lớp.

## Dữ liệu và giấy phép

Hai bộ dữ liệu gốc lấy nguyên vẹn từ kho CoMuNeLab, theo giấy phép ODbL 1.0 (xem `DATA_LICENSE.md`). Các tệp từng lớp trong `data/AUCS/` và `data/Lazega/` là bản tách ra từ dữ liệu gốc. Khi dùng lại, hãy trích dẫn theo hướng dẫn trong kho gốc.

## Tài liệu tham khảo

A. Santra, F. A. Irany, K. Madduri, S. Chakravarthy, and S. Bhowmick, "Efficient community detection in multilayer networks using Boolean compositions," *Front. Big Data*, vol. 6, Art. no. 1144793, 2023, doi: 10.3389/fdata.2023.1144793. Bản PDF trong `tai-lieu/` được đăng lại theo giấy phép Creative Commons Attribution (CC BY) của tạp chí.
