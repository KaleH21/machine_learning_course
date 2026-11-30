# Quy chuẩn giao diện website giáo trình Machine Learning

Áp dụng cho trang chủ, lộ trình, bài học, dự án và danh mục tài liệu. Ưu tiên giúp người học tìm đúng bài, đọc liền mạch và thao tác dễ dàng trên máy tính lẫn điện thoại.

## 1. Nguyên tắc chung

- Dùng giao diện tĩnh, sáng và rõ ràng. Các thao tác mở mục lục, xem lời giải và sao chép mã phản hồi ngay. Bỏ hiệu ứng chuyển cảnh, cuộn tự động và chuyển động trang trí.
- Dùng khoảng trắng, kiểu chữ và đường viền mảnh để tạo thứ bậc. Dành màu nhấn cho liên kết, nút chính và mục đang chọn. Giữ cùng kiểu trình bày cho các thành phần có cùng chức năng.
- Mỗi trang có một tiêu đề chính. Dùng tên mục cụ thể như **Lộ trình**, **Danh sách bài**, **Mục lục bài này** và **Tải PDF**. Chỉ hiện nút khi có hành động tương ứng.
- Nội dung bài học luôn dùng được bằng trình duyệt thông thường. Các tính năng bổ trợ như sao chép mã không được làm gián đoạn việc đọc hoặc chọn nội dung thủ công.

## 2. Nguồn nội dung và điều hướng

- Dùng [`lo_trinh.md`](lo_trinh.md) để lấy tên chặng, thứ tự bài và số buổi dự kiến. Dùng các tệp bài trong `bai_hoc/` để xác định bài nào có nội dung. Đối chiếu bằng mã bài, kể cả khi tên tệp có số `0` đệm.
- Lộ trình đi từ **Nền tảng 0–3** đến **Computer Vision hoặc NLP**, rồi đến **Triển khai**. Mục chỉ có đề cương hiện chữ **Chưa có bài**. Mục có tệp bài hợp lệ mở được ngay, kể cả khi đoạn mô tả tiến độ trong lộ trình chưa cập nhật.
- Dùng Markdown làm nguồn nội dung. Bố cục, màu sắc, điều hướng và các khối giao diện nằm trong mẫu trang dùng chung. Giữ nguyên văn bản, thứ tự mục, công thức, dữ liệu và thụt lề mã nguồn khi hiển thị lên web.
- Lấy tiêu đề trang từ H1 của bài. Tạo mục lục từ các tiêu đề thực tế, giữ thứ tự xuất hiện và bỏ qua các dòng trông giống tiêu đề bên trong mã. Một mục tùy chọn chỉ hiện khi bài có nội dung tương ứng.
- Dùng cùng một đường dẫn cho một bài khi mở từ lộ trình, tìm kiếm hoặc danh mục dự án. Tài liệu hướng dẫn biên soạn trong repo phục vụ người soạn bài. Danh mục công khai lấy từ bài học, lộ trình và tài nguyên được chọn đưa lên web.

## 3. Bố cục từng trang

| Trang | Thứ tự và nội dung |
| --- | --- |
| **Trang chủ** | Tên khóa học và mô tả ngắn → nút **Bắt đầu học** dẫn tới bài 0.1 → các hướng học **Nền tảng**, **Computer Vision**, **NLP** và **Triển khai**. Mỗi hướng dẫn tới đúng phần trong lộ trình. |
| **Lộ trình** | Tổng quan đường học → các giai đoạn theo thứ tự → danh sách bài và dự án theo từng giai đoạn. Hiện số buổi khi lộ trình có ghi. |
| **Bài học** | Đường dẫn phân cấp → tên bài → nội dung → **Bài trước** và **Bài tiếp theo**. Khi có bản PDF tương ứng, đặt **Tải PDF** cạnh thông tin đầu bài. |
| **Dự án** | Danh sách dự án có bài hướng dẫn. Mỗi mục hiện mã bài, tên dự án và sản phẩm đầu ra nếu bài có nêu. Liên kết mở đúng trang bài dự án. |
| **Tài liệu** | Hai nhóm **PDF bài học** và **Sách tham khảo**. Dùng tên dễ nhận biết và chỉ hiện liên kết mở hoặc tải cho tài liệu có sẵn để cung cấp trên web. |

Thanh điều hướng chung gồm tên khóa học, **Lộ trình**, **Dự án**, **Tài liệu** và **Tìm bài**. Tên khóa học dẫn về trang chủ. Tìm kiếm nhận mã hoặc từ khóa tiếng Việt, với kết quả hiện mã bài và tên giai đoạn. Khi không có kết quả, hiện thông báo ngay tại ô tìm kiếm.

## 4. Trang bài học

### Bố cục đọc

- Trên màn hình rộng, dùng ba cột. **Danh sách bài** ở trái, nội dung ở giữa và **Mục lục bài này** ở phải. Làm nổi bật bài đang mở. Mục lục ưu tiên H2 và chỉ thêm H3 khi cần để người học tìm được bước thực hành hoặc mục con quan trọng.
- Trên màn hình hẹp, dùng một cột nội dung, đặt nút **Danh sách bài** và **Mục lục** gần đầu bài. Khi chọn một mục, đóng menu và đưa người học đến đúng vị trí. Chuyển sang bố cục một cột trước khi hai cột bên làm phần đọc quá hẹp.
- Giữ đường dẫn phân cấp ở đầu bài, ví dụ `Lộ trình › Deep Learning › Bài 3.4`. Cuối bài hiện tên của bài liền trước và liền sau theo lộ trình. Ở đầu hoặc cuối một nhánh, chỉ hiện đích điều hướng có thật.

### Cách trình bày từng loại nội dung

| Nội dung trong bài | Cách hiển thị |
| --- | --- |
| **Mục tiêu và kiến thức cần ôn** | Danh sách ngắn, dễ quét mắt. Giữ liên kết tới bài trước khi nguồn có liên kết hoặc đã đối chiếu đúng mã bài. |
| **Mở đầu, trực giác và lý thuyết** | Giữ mạch đọc theo nguồn. Dùng khoảng cách giữa các mục. Giữ thuật ngữ, công thức, giải thích ký hiệu và ví dụ tính tay gần nhau theo vị trí trong bài. Cho công thức rộng cuộn trong vùng hiển thị. |
| **Hình, bảng và sơ đồ chữ** | Giữ chú thích, mô tả thay thế và nguồn nếu có. Cho bảng rộng và sơ đồ chữ cuộn trong vùng của chúng. Ảnh co theo cột đọc, có thể mở kích thước đầy đủ khi cần xem nhãn hoặc chi tiết. |
| **Lưu ý và lỗi thường gặp** | Dùng nhãn rõ như **Lưu ý** hoặc **Lỗi thường gặp**. Nếu nguồn có đủ thông tin, trình bày dấu hiệu và cách sửa theo cặp. Nhãn và nội dung phải hiểu được khi bỏ màu. |
| **Tóm tắt, ứng dụng và đọc thêm** | Dùng danh sách, đoạn văn hoặc bảng theo nguồn. Đặt liên kết tài liệu bên cạnh tên tài liệu tương ứng. |
| **Trắc nghiệm, bài tập và flashcard** | Hiện câu hỏi, lựa chọn và yêu cầu theo thứ tự nguồn. Có thể mở mặt sau flashcard hoặc đáp án bằng nút có nhãn rõ. Giữ nguyên giải thích đáp án, mã khung và lời giải. |
| **Đáp án và lời giải** | Mặc định thu gọn khi nhận diện được mục đáp án. Giữ đúng vị trí trong bài gốc. Mục lục phải dẫn được tới phần này và người dùng có thể mở bằng bàn phím. |

Bài lý thuyết và bài dự án dùng cùng khung trang. Bài lý thuyết giữ dòng đọc liền mạch, kể cả khi mã xen giữa các phần. Với bài dự án, ưu tiên đưa các phần triển khai và bước chạy vào mục lục. Khi các bài cũ dùng tên mục khác nhau, áp dụng thành phần chuyên biệt ở nơi nhận diện rõ. Các mục còn lại hiển thị đầy đủ như nội dung bài thông thường.

## 5. Khối mã và kết quả

- Dùng một mẫu khối mã chung cho các đoạn có thể sao chép và chạy. Thanh đầu khối hiện nhãn ngôn ngữ, tên ô khi bài có ghi và nút **Sao chép**. Tô màu cú pháp sao cho mã vẫn đọc rõ trên nền khối.
- Giữ mỗi ô Python, Colab hoặc lệnh cài thư viện ở một khối riêng. Giữ tiêu đề ô, điều kiện cần chạy trước và thứ tự của các ô. Chỉ chép mã gốc của khối, gồm các dòng trống, chú thích và khoảng thụt lề. Sau khi chép thành công, hiện **Đã sao chép** ngay tại nút.
- Dùng khối **Kết quả mẫu** ngay dưới ô tương ứng khi nguồn chỉ rõ đó là đầu ra. Dùng khối chữ giữ nguyên khoảng trắng cho sơ đồ và dữ liệu dạng `text`. Cùng một nhãn Markdown `text` có thể biểu diễn nhiều loại nội dung, nên dựa thêm vào tiêu đề hoặc chú thích của bài trước khi gắn nhãn **Kết quả mẫu**.
- Cho dòng mã dài cuộn ngang trong khối. Giữ nút sao chép trong tầm nhìn kể cả khi phần mã được cuộn. Cho phép chọn mã thủ công và thông báo tại chỗ nếu nút sao chép gặp lỗi.
- Chỉ hiện **Mở Colab** khi bài có liên kết notebook hoặc tài nguyên Colab tương ứng.

## 6. Chữ, màu và khoảng cách

| Thành phần | Quy tắc mặc định |
| --- | --- |
| **Chữ nội dung** | Chọn một họ chữ hỗ trợ đầy đủ tiếng Việt. Dùng khoảng 16–18 px, giãn dòng 1,6–1,75. Giới hạn chiều rộng cột đọc khoảng 70 ký tự mỗi dòng khi đủ chỗ. |
| **Tiêu đề** | Tạo thứ bậc rõ bằng cỡ chữ, độ đậm và khoảng cách. H1 dễ thấy nhất. Tiêu đề dài được xuống dòng trên điện thoại. |
| **Mã và đầu ra** | Dùng phông monospace, cỡ khoảng 14–15 px. Giữ độ tương phản của cả mã, chú thích và kết quả. |
| **Màu** | Dùng nền sáng, chữ đậm màu và một màu nhấn. Dùng thêm chữ, biểu tượng hoặc đường viền để thể hiện trạng thái cần phân biệt. |
| **Khoảng cách** | Dùng nhịp 8, 16, 24 và 32 px làm mốc. Dành khoảng cách lớn hơn giữa hai mục chính so với các phần tử trong cùng một mục. |
| **Điều khiển** | Nút có nhãn rõ và vùng chạm đủ rộng. Hiện viền focus khi dùng bàn phím. Liên kết trong nội dung có gạch chân để dễ nhận ra. |

## 7. Kiểm tra trước khi đưa giao diện vào sử dụng

- [ ] Nút **Bắt đầu học** trên trang chủ mở đúng bài 0.1. Menu lộ trình, tìm kiếm và dự án dẫn đúng bài. Các đề cương chưa có bài hiện trạng thái rõ.
- [ ] Kiểm tra một bài mở đầu, một bài có công thức và mã xen kẽ, một bài Colab nhiều ô và một bài dự án. So với nguồn để phát hiện thiếu mục, đảo thứ tự hoặc mất định dạng.
- [ ] Sao chép thử từng loại mã có trong bài mẫu, gồm Python và lệnh cài đặt. Kiểm tra nguyên dòng, khoảng thụt lề và thứ tự ô. Đối chiếu khối đầu ra với ô tạo ra nó.
- [ ] Mở thử ở màn hình rộng và điện thoại. Trang không bị cuộn ngang toàn bộ khi gặp tiêu đề dài, bảng rộng, công thức hoặc mã. Các menu dùng được mà vẫn dễ quay lại chỗ đang đọc.
- [ ] Dùng bàn phím để mở menu, tìm bài, sao chép mã và xem lời giải. Kiểm tra thứ tự focus, nhãn nút và phản hồi thao tác.
- [ ] Kiểm tra dấu tiếng Việt, ảnh, công thức, liên kết mục lục, bài trước/sau và PDF ở những bài có tài liệu đi kèm.
