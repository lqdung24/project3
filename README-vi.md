# RL-MAC — Bản dịch tiếng Việt

## Các tệp

- `rl-mac.pdf`: PDF gốc, không chỉnh sửa.
- `rl-mac-vi.tex`: mã LaTeX tiếng Việt.
- `references.tex`: 37 tài liệu tham khảo, giữ thông tin thư mục và nhan đề gốc để tra cứu.
- `rl-mac-vi.pdf`: bản PDF tiếng Việt sau khi biên dịch.
- `figures/figure-01.pdf` … `figure-11.pdf`: 11 hình cắt từ PDF gốc, giữ nội dung vector và màu sắc.
- `figures/manifest.json`: trang nguồn và tọa độ cắt từng hình (đơn vị point, gốc tọa độ phía trên bên trái).
- `crop_figures.py`: chương trình tái tạo các hình cắt; cần Python và PyMuPDF.
- `build.sh`: biên dịch bằng Tectonic hoặc XeLaTeX.
- `rl-mac-original.txt`: văn bản trích từ bản gốc để đối chiếu.

## Biên dịch

Yêu cầu: Tectonic hoặc XeLaTeX và phông FreeSerif, DejaVu Sans hỗ trợ tiếng Việt.

```bash
bash build.sh
```

Hoặc:

```bash
tectonic --keep-logs rl-mac-vi.tex
```

Tectonic có thể cần Internet ở lần đầu để tải các gói LaTeX. Các hình cắt đã có sẵn; không cần chạy lại chương trình Python để biên dịch.

## Nguyên tắc trình bày và đối chiếu

- Giữ bố cục hai cột, tiêu đề, tác giả, tóm tắt, từ khóa, chú thích tác giả/tài trợ, 7 mục chính cùng các tiểu mục, 3 thuật toán, 11 hình và 37 tài liệu tham khảo.
- Giữ số công thức (1)–(24), bao gồm các ràng buộc đánh số a/b/c, và các giá trị mô phỏng trong bản gốc.
- Nội dung và chú thích hình được dịch sang tiếng Việt. Chữ bên trong hình cắt giữ nguyên bản gốc theo yêu cầu sử dụng hình từ PDF; các chú thích tiếng Việt giải thích nhãn chính. Nhan đề tài liệu tham khảo, tên tác giả và tên tạp chí được giữ nguyên để tránh sai lệch khi tra cứu.
- Không cố định hình vào đúng trang gốc: tiếng Việt có độ dài khác tiếng Anh nên ngắt dòng, ngắt trang và vị trí hình có thể thay đổi. Cấu trúc và thứ tự nội dung vẫn được giữ.
- Các bất nhất kỹ thuật có sẵn trong bài gốc không được tự ý sửa: ví dụ biểu thức gradient (13), cách dùng chỉ số kết thúc lượt trong thuật toán, việc dùng ký hiệu L cho cả kích thước không gian hành động và dung lượng bộ nhớ, đơn vị lượng tử hóa pin 5 dBm. Không nên xem bản dịch là bản hiệu đính các công thức của tác giả.
- Chuẩn hóa một số lỗi trình bày hiển nhiên, như “Possion” thành “Poisson”, chỉ số trạng thái ban đầu trong Thuật toán 3, và biến hành động cực đại trong phương trình Bellman. Nội dung Mục VI gọi chung là “các thuật toán” thay vì “hai thuật toán”, vì bài gốc thực tế trình bày ba thuật toán.

Bản dịch phục vụ đọc hiểu, học tập và đối chiếu với bài gốc của Man Chu, Hang Li, Xuewen Liao và Shuguang Cui, arXiv:1805.05929v2 (21/9/2018).
