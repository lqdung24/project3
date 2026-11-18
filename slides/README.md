# Slide LaTeX — Beamer + Moloch

- File chính: `main.tex`, mã hóa UTF-8, hỗ trợ tiếng Việt, tỉ lệ 16:9.
- Theme Moloch **2.3.1**, tải từ CTAN và sinh bằng docstrip, nằm trong `theme/`. Bản quyền theme: `theme/LICENSE-Moloch` (CC BY-SA 4.0). Không cần cài Moloch toàn hệ thống.
- Bộ biên dịch Tectonic **0.17.0** cho Linux x86_64: `.tools/tectonic` (bản musl chính thức từ dự án Tectonic trên GitHub). Bộ biên dịch nằm riêng trong thư mục slide, không thay đổi cấu hình hệ thống.
- Phông cần có: FreeSerif, DejaVu Sans, DejaVu Sans Mono; đã có trên máy hiện tại.
- Thư mục đầu ra: `build/`.
- Hình mẫu dùng lại `../figures/figure-01.pdf` từ báo cáo; khi chuyển sang máy khác, giữ thư mục `figures/` ở cạnh `slides/`, hoặc chép hình vào `slides/figures/`.

## Biên dịch trên máy hiện tại

```bash
cd '/home/lqdung/Downloads/8. project 3/slides'
bash build.sh
```

Mở PDF:

```bash
xdg-open build/main.pdf
```

Hoặc gọi trực tiếp bộ biên dịch đi kèm:

```bash
mkdir -p build
./.tools/tectonic --keep-logs --outdir build main.tex
```

Tectonic tự chạy lại khi cần cập nhật mục lục và số trang. Lần đầu có thể cần Internet để tải các gói; những lần sau tận dụng bộ nhớ đệm.

## Nếu đã cài TeX Live / XeLaTeX

Chạy trong `slides/`:

```bash
mkdir -p build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

Nếu có `latexmk`, dùng một lệnh:

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Theo dõi và tự biên dịch sau mỗi lần lưu (cần latexmk + XeLaTeX):

```bash
latexmk -xelatex -pvc -interaction=nonstopmode -outdir=build main.tex
```

Không dùng pdfLaTeX vì file dùng `fontspec` và Unicode.

## Sửa nội dung

### Xem lỗi rõ hơn trong VS Code

- Dùng extension **LaTeX Workshop**. Cấu hình `.vscode/settings.json` có sẵn cho cả khi mở thư mục dự án và khi chỉ mở `slides/`, dùng Tectonic đi kèm.
- Nhấn `Ctrl+Alt+B` để build; mở **Problems** bằng `Ctrl+Shift+M` để xem và bấm vào lỗi. Các file `w9.tex`, `w10.tex` đã khai báo file gốc là `main.tex`.
- Xem log đầy đủ bằng lệnh **LaTeX Workshop: View LaTeX compiler logs** trong Command Palette; log cũng được giữ ở `build/main.log`. Thông báo lỗi/cảnh báo được bật; thông báo overfull/underfull box được ẩn khỏi Problems để bớt nhiễu, không bị xóa khỏi log.
- `\errorcontextlines=50` bổ sung ngữ cảnh macro khi gặp lỗi. Với Beamer, lỗi vẫn có thể trỏ tới `\end{frame}` vì nội dung frame được xử lý cùng lúc: kiểm tra cả frame phía trên, nhất là công thức thiếu `$...$`, dấu ngoặc và cặp `\begin`/`\end`.
- Nếu cấu hình chưa áp dụng, chạy **Developer: Reload Window**, rồi build lại. Cấu hình không tự sửa lỗi cú pháp trong nội dung.

Sửa `\title`, `\subtitle`, `\author`, `\institute`, `\date` trong `main.tex`. Đây là bộ khung ban đầu, không phải bản slide hoàn chỉnh của bài báo.

Thêm slide:

```latex
\begin{frame}{Tiêu đề slide}
  \begin{itemize}
    \item Nội dung thứ nhất.
    \item Nội dung thứ hai.
  \end{itemize}
\end{frame}
```

Thêm mục bằng `\section{Tên mục}`; Moloch tự tạo trang chuyển mục. Mục lục được tạo bằng `\tableofcontents`.
