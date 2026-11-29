# Quy chuẩn biên soạn giáo trình AI

Áp dụng cho mọi bài trong `bai_hoc/`. Khi tạo bài mới, đọc `lo_trinh.md`, `system.md` và `new_lesson.md` để lấy đúng mã bài, kiến thức tiên quyết và yêu cầu sư phạm. Dùng quy chuẩn này cho định dạng Markdown và xuất sách. Khi được yêu cầu chỉ sửa định dạng, giữ nguyên văn bản, dữ liệu, công thức, thứ tự các mục và nội dung các khối mã.

## Cấu trúc Markdown của một bài

- Lưu UTF-8. Đặt một bài trong một file theo mẫu `bai_hoc/giai_doan_3/bai_3.13_phan_loai_mnist.md`. Dùng mã bài theo lộ trình. Giữ tên file và đường dẫn ổn định sau khi xuất bản.
- Dùng đúng một H1 cho tên bài, ví dụ `# Bài 3.13 – Phân loại chữ số viết tay MNIST`. Dùng H2 cho mục chính, H3 cho mục con và H4 khi cần chia nhỏ hơn. Với bài dự án, dùng H2 cho từng phần và H3 cho các bước trong phần.
- Để một dòng trắng giữa tiêu đề, đoạn văn, danh sách, bảng và khối mã. Dùng bảng Markdown có hàng tiêu đề và hàng phân cách. Dùng danh sách hoặc chia bảng dài thành hai bảng nếu nhiều cột khiến chữ khó đọc trên A4.
- Đi từ mục tiêu và kiến thức cần ôn đến tình huống, trực giác, lý thuyết, ví dụ tính tay, thực hành, phân tích lỗi và ôn tập. Mỗi thuật ngữ mới có tên tiếng Anh, nghĩa tiếng Việt và ví dụ. Khi có công thức, giải thích ký hiệu, đơn vị và một phép tính bằng số nhỏ.
- Đặt đáp án và lời giải cuối bài, dưới tiêu đề riêng. Dùng Markdown thuần để hỗ trợ Notion và bản in. Với nội dung cần ngắt trang, xử lý ở mẫu xuất sách.

## Mã nguồn, kết quả và hình minh họa

- Gắn ngôn ngữ cho khối fenced. Dùng `python` cho Python, `powershell` hoặc `bash` cho lệnh tương ứng, `json` cho JSON và `text` cho đầu ra console hoặc sơ đồ chữ. Dùng mã nội tuyến cho tên biến, hàm và lệnh ngắn.
- Mỗi ô Colab làm một việc. Nêu đầu vào, các ô cần chạy trước và kết quả dự kiến. Đặt lệnh cài thư viện trong ô riêng. Chú thích bằng tiếng Việt ở bước có quyết định quan trọng. Đưa đầu ra mẫu vào khối riêng để người đọc dễ sao chép mã.
- Khi hợp lý, tính tay hoặc viết một phiên bản nhỏ từ đầu trước khi dùng thư viện. Cho người học thấy shape, đơn vị, cách đọc đầu ra và lỗi thường gặp. Ghi nguồn dữ liệu, seed cho ví dụ có ngẫu nhiên và mức dao động nếu kết quả phụ thuộc môi trường.
- Với bài mới, ưu tiên dòng mã khoảng 80 ký tự hoặc ngắn hơn bằng cách chia biểu thức hợp lệ. Giữ thụt lề theo ngôn ngữ. Nếu ví dụ cần nhiều đoạn, ghi rõ thứ tự chạy. Chạy lại các ô theo thứ tự trong môi trường phù hợp và chỉ ghi đã kiểm tra khi có kết quả thực tế.
- Hình có mô tả thay thế, chú thích nêu ý cần quan sát và nguồn nếu dùng tài nguyên ngoài. Dùng đường dẫn tương đối tới file ảnh. Nhãn trục, đơn vị và ký hiệu cần đọc được khi in ở tỉ lệ thực.

## Ghép và dàn trang sách A4

- Chọn khổ A4 dọc (210 × 297 mm). Dùng lề trong 25 mm, lề ngoài 20 mm, lề trên và dưới 20 mm làm mặc định khi dàn trang. Bản in hai mặt dùng lề đối xứng. Dùng chữ thân bài 11 pt, mã monospace khoảng 9–10 pt và phông chữ hỗ trợ tiếng Việt.
- Chuẩn bị bìa riêng trong cấu hình xuất sách. Bìa có tên sách, phụ đề nếu có, tác giả và phiên bản hoặc năm phát hành. Dùng thông tin đã xác nhận. Bìa không hiện số trang. Tiếp theo là mục lục sinh từ tiêu đề rồi đến các phần và chương.
- Ghép theo thứ tự trong `lo_trinh.md`. Chỉ đưa bài đã biên soạn vào bản xuất. Giai đoạn và nhánh là các phần của sách. Khi công cụ xuất cần tiêu đề phần, chèn tiêu đề đó và điều chỉnh cấp chương trong bước ghép để các tệp bài riêng vẫn giữ một H1.
- Bắt đầu mỗi chương trên trang mới bằng mẫu dàn trang. Giữ tiêu đề cùng đoạn theo sau, hình cùng chú thích, lặp hàng tiêu đề bảng dài và cho phép xuống dòng hiển thị trong khối mã. Giữ nguyên mã khi xuất.
- Kiểm tra PDF sau khi xuất. Đối chiếu khổ trang, bìa, mục lục, thứ tự và số trang. Kiểm tra dấu tiếng Việt, ký hiệu toán, liên kết, hình, bảng và dòng mã bị cắt ở mép trang. Sửa lỗi dàn trang trong mẫu xuất. Với bài cũ, không sửa nội dung để ép vừa trang.
