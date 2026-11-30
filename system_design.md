# Quy chuẩn giao diện website giáo trình Machine Learning

Áp dụng cho trang chủ, lộ trình, bài học, dự án và danh mục tài liệu. Ưu tiên giúp người học tìm đúng bài, đọc liền mạch và thao tác dễ dàng trên máy tính lẫn điện thoại.

## 1. Nguyên tắc chung

- Dùng giao diện tĩnh, sáng và rõ ràng. Các thao tác mở mục lục, xem lời giải và sao chép mã phản hồi ngay. Liên kết mục lục đưa người học đến vị trí đích ngay, không dùng hiệu ứng cuộn hay chuyển cảnh.
- Dùng khoảng trắng, kiểu chữ và đường viền mảnh để tạo thứ bậc. Dành màu nhấn cho liên kết, nút chính và mục đang chọn. Giữ cùng kiểu trình bày cho các thành phần có cùng chức năng.
- Mỗi trang có một tiêu đề chính. Dùng tên mục cụ thể như **Lộ trình**, **Danh sách bài**, **Mục lục bài này** và **Tải PDF**. Chỉ hiện nút khi có hành động tương ứng.
- Nội dung bài học luôn dùng được bằng trình duyệt thông thường. Các tính năng bổ trợ như sao chép mã không được làm gián đoạn việc đọc hoặc chọn nội dung thủ công.

## 2. Nguồn nội dung và điều hướng

- Dùng [`lo_trinh.md`](lo_trinh.md) để lấy tên chặng, thứ tự bài và số buổi dự kiến. Dùng các tệp bài trong `bai_hoc/` để xác định bài nào có nội dung. Khi đối chiếu, chuẩn hóa từng phần số của mã bài và so tiền tố nhánh không phân biệt hoa thường. Ví dụ, `2.5` và `2.05` là cùng một mã, còn `2.10` và `2.1` là hai mã khác nhau. Nếu hai tệp cùng khớp một mã, dừng bản dựng và báo tên cả hai tệp để sửa.
- Mục bổ sung được khai báo bằng liên kết trực tiếp trong lộ trình, như [Kiểm tra đầu ra Giai đoạn 0–3](bai_hoc/giai_doan_3/kiem_tra_dau_ra_nen_tang.md). Dùng H1 làm tên hiển thị và dùng vị trí khai báo trong lộ trình để đặt mục sau Project 3.13, trước khi rẽ nhánh. Mục này mở và tìm được bằng tiêu đề, phần mã bài để trống.
- Lộ trình đi từ **Nền tảng 0–3** đến **Computer Vision hoặc NLP**, rồi đến **Triển khai**. Mục chỉ có đề cương hiện chữ **Chưa có bài**. Mục có tệp bài hợp lệ mở được ngay, kể cả khi đoạn mô tả tiến độ trong lộ trình chưa cập nhật.
- Dùng Markdown làm nguồn nội dung. Bố cục, màu sắc, điều hướng và các khối giao diện nằm trong mẫu trang dùng chung. Giữ nguyên văn bản, thứ tự mục, công thức, dữ liệu và thụt lề mã nguồn khi hiển thị lên web.
- Lấy tiêu đề trang từ H1 của bài. Tạo mục lục từ các tiêu đề thực tế, giữ thứ tự xuất hiện và bỏ qua các dòng trông giống tiêu đề bên trong mã. Một mục tùy chọn chỉ hiện khi bài có nội dung tương ứng.
- Dùng một URL ổn định cho mỗi bài từ lộ trình, tìm kiếm và danh mục dự án. Khi dựng site, chuyển liên kết Markdown nội bộ sang URL tương ứng, kể cả fragment trỏ tới một tiêu đề, ví dụ `../../lo_trinh.md#cv5`. Mục lục và liên kết vào sâu dùng cùng ID tiêu đề. Kiểm tra tệp đích và fragment trong bản dựng để phát hiện liên kết hỏng trước khi phát hành.
- Danh mục công khai lấy từ bài học, lộ trình và tài nguyên được chọn đưa lên web. Tài liệu hướng dẫn biên soạn trong repo phục vụ người soạn bài.

## 3. Bố cục từng trang

| Trang | Thứ tự và nội dung |
| --- | --- |
| **Trang chủ** | Tên khóa học và mô tả ngắn → nút **Bắt đầu học** dẫn tới bài 0.1 → các hướng học **Nền tảng**, **Computer Vision**, **NLP** và **Triển khai**. Mỗi hướng dẫn tới đúng phần trong lộ trình. |
| **Lộ trình** | Tổng quan đường học → các giai đoạn theo thứ tự → danh sách bài và dự án theo từng giai đoạn. Hiện số buổi khi lộ trình có ghi. |
| **Bài học** | Đường dẫn phân cấp → tên bài → nội dung → **Bài trước** và **Bài tiếp theo**. Đặt **Tải PDF** cạnh thông tin đầu bài khi có bản PDF hiện hành theo quy tắc bên dưới. |
| **Dự án** | Danh sách dự án có bài hướng dẫn. Mỗi mục hiện mã bài, tên dự án và sản phẩm đầu ra nếu bài có nêu. Liên kết mở đúng trang bài dự án. |
| **Tài liệu** | Hai nhóm **PDF bài học** và **Sách tham khảo**. Dùng tên dễ nhận biết và chỉ hiện liên kết mở hoặc tải cho tài liệu có sẵn để cung cấp trên web. |

Thanh điều hướng chung gồm tên khóa học, **Lộ trình**, **Dự án**, **Tài liệu** và **Tìm bài**. Tên khóa học dẫn về trang chủ.

### Tìm bài

- Nhận mã đã chuẩn hóa và từ khóa tiếng Việt có dấu hoặc không dấu, kể cả `đ` và `d` khi tìm không dấu. Ưu tiên kết quả khớp chính xác mã bài trước kết quả theo tiêu đề. Hiển thị tiêu đề có dấu, mã bài nếu có và tên giai đoạn hoặc mục chứa nó.
- Ô tìm kiếm có nhãn **Tìm bài**. Thông báo trạng thái đang tải, không có kết quả hoặc không tải được ngay tại ô tìm kiếm. Trình đọc màn hình nhận được thông báo mà không cần chuyển focus. Khi tìm kiếm gặp lỗi, người học vẫn mở bài từ **Lộ trình**.

### Phiên bản PDF

- Dùng **Tải PDF** cho bản xuất từ cùng phiên bản Markdown với trang đang hiển thị. Ghi phiên bản nguồn khi xuất để bản dựng kiểm tra được PDF có còn khớp hay không. Áp dụng cùng quy tắc ở trang bài học và danh mục tài liệu.
- Nếu chủ động cung cấp bản trước, dùng nhãn **PDF bản cũ** kèm phiên bản hoặc ngày xuất đã xác minh. Ẩn nút tải khi thiếu tệp hoặc thiếu thông tin để ghi nhãn đúng.

## 4. Trang bài học

### Bố cục đọc

- Trên màn hình rộng, dùng ba cột. **Danh sách bài** ở trái, nội dung ở giữa và **Mục lục bài này** ở phải. Làm nổi bật bài đang mở. Mục lục ưu tiên H2 và chỉ thêm H3 khi cần để người học tìm được bước thực hành hoặc mục con quan trọng.
- Trên màn hình hẹp, dùng một cột nội dung, đặt nút **Danh sách bài** và **Mục lục** gần đầu bài. Khi chọn một mục, đóng menu và đưa người học đến đúng vị trí. Chuyển sang bố cục một cột trước khi hai cột bên làm phần đọc quá hẹp.
- Giữ đường dẫn phân cấp ở đầu bài, ví dụ `Lộ trình › Deep Learning › Bài 3.4`. **Bài trước** và **Bài tiếp theo** theo thứ tự các mục đã có nội dung trong cùng chặng học: Nền tảng 0–3, Computer Vision, NLP hoặc Triển khai. Sau Project 3.13, **Bài tiếp theo** dẫn tới kiểm tra đầu ra. Cuối chặng, liên kết về phần chọn nhánh trong lộ trình nếu có đích phù hợp.

### Cách trình bày từng loại nội dung

| Nội dung trong bài | Cách hiển thị |
| --- | --- |
| **Mục tiêu và kiến thức cần ôn** | Danh sách ngắn, dễ quét mắt. Giữ liên kết tới bài trước khi nguồn có liên kết hoặc đã đối chiếu đúng mã bài. |
| **Mở đầu, trực giác và lý thuyết** | Giữ mạch đọc theo nguồn. Dùng khoảng cách giữa các mục. Giữ thuật ngữ, công thức, giải thích ký hiệu và ví dụ tính tay gần nhau theo vị trí trong bài. Cho công thức rộng cuộn trong vùng hiển thị. |
| **Hình, bảng và sơ đồ chữ** | Giữ chú thích, mô tả thay thế và nguồn nếu có. Cho bảng rộng và sơ đồ chữ cuộn trong vùng của chúng. Ảnh co theo cột đọc, có thể mở kích thước đầy đủ khi cần xem nhãn hoặc chi tiết. |
| **Lưu ý và lỗi thường gặp** | Dùng nhãn rõ như **Lưu ý** hoặc **Lỗi thường gặp**. Nếu nguồn có đủ thông tin, trình bày dấu hiệu và cách sửa theo cặp. Nhãn và nội dung phải hiểu được khi bỏ màu. |
| **Tóm tắt, ứng dụng và đọc thêm** | Dùng danh sách, đoạn văn hoặc bảng theo nguồn. Đặt liên kết tài liệu bên cạnh tên tài liệu tương ứng. |
| **Trắc nghiệm, bài tập và flashcard** | Hiện câu hỏi, lựa chọn và yêu cầu theo thứ tự nguồn. Có thể mở mặt sau flashcard hoặc đáp án bằng nút có nhãn rõ. Giữ nguyên giải thích đáp án, mã khung và lời giải. |
| **Đáp án và lời giải** | Thu gọn mục có vai trò tự kiểm tra, như **Đáp án và lời giải** cuối bài kiểm tra. Giữ đúng vị trí trong bài gốc. |

Bài lý thuyết và bài dự án dùng cùng khung trang. Với bài dự án, ưu tiên đưa các bước chạy vào mục lục. Mặc định giữ mở phần hướng dẫn cần để chạy bước sau, ví dụ **Lời giải tham khảo A1** của Project 2.19. Khi vai trò của mục chưa rõ, giữ mở nội dung.

Dùng điều khiển mở đáp án có nhãn rõ, thao tác được bằng bàn phím và công bố trạng thái mở hoặc đóng. Ưu tiên `details` và `summary` trong mẫu HTML để thao tác vẫn dùng được khi tắt JavaScript. Khi người học chọn mục lục hoặc mở URL trỏ tới tiêu đề nằm trong một mục thu gọn, mở mục chứa tiêu đề trước khi đưa người học đến đích. [Mẫu mở và đóng nội dung của W3C](https://www.w3.org/WAI/ARIA/apg/patterns/disclosure/)

## 5. Khối mã và kết quả

- Dùng một mẫu khối mã chung cho các đoạn có thể sao chép và chạy. Thanh đầu khối hiện nhãn ngôn ngữ, tên ô khi bài có ghi và nút **Sao chép**. Tô màu cú pháp sao cho mã vẫn đọc rõ trên nền khối.
- Giữ mỗi ô Python, Colab hoặc lệnh cài thư viện ở một khối riêng. Giữ tiêu đề ô, điều kiện cần chạy trước và thứ tự của các ô. Chỉ chép mã gốc của khối, gồm các dòng trống, chú thích và khoảng thụt lề. Sau khi chép thành công, hiện **Đã sao chép** ngay tại nút và thông báo qua vùng trạng thái cho trình đọc màn hình. Giữ focus ở nút.
- Dùng khối **Kết quả mẫu** ngay dưới ô tương ứng khi nguồn chỉ rõ đó là đầu ra. Dùng khối chữ giữ nguyên khoảng trắng cho sơ đồ và dữ liệu dạng `text`. Cùng một nhãn Markdown `text` có thể biểu diễn nhiều loại nội dung, nên dựa thêm vào tiêu đề hoặc chú thích của bài trước khi gắn nhãn **Kết quả mẫu**.
- Cho dòng mã dài cuộn ngang trong khối. Giữ nút sao chép trong tầm nhìn kể cả khi phần mã được cuộn. Cho phép chọn mã thủ công và thông báo tại chỗ nếu nút sao chép gặp lỗi.
- Chỉ hiện **Mở Colab** khi bài có liên kết notebook hoặc tài nguyên Colab tương ứng.

## 6. Chữ, màu và khoảng cách

| Thành phần | Quy tắc mặc định |
| --- | --- |
| **Chữ nội dung** | Chọn một họ chữ hỗ trợ đầy đủ tiếng Việt. Dùng khoảng 16–18 px, giãn dòng 1,6–1,75. Giới hạn chiều rộng cột đọc khoảng 70 ký tự mỗi dòng khi đủ chỗ. |
| **Tiêu đề** | Tạo thứ bậc rõ bằng cỡ chữ, độ đậm và khoảng cách. H1 dễ thấy nhất. Tiêu đề dài được xuống dòng trên điện thoại. |
| **Mã và đầu ra** | Dùng phông monospace, cỡ khoảng 14–15 px. Giữ độ tương phản của cả mã, chú thích và kết quả. |
| **Màu** | Dùng nền sáng, chữ đậm màu và một màu nhấn. Tương phản chữ thường tối thiểu 4,5:1, kể cả chú thích trong mã. Dùng thêm chữ, biểu tượng hoặc đường viền để thể hiện trạng thái cần phân biệt. |
| **Khoảng cách** | Dùng nhịp 8, 16, 24 và 32 px làm mốc. Dành khoảng cách lớn hơn giữa hai mục chính so với các phần tử trong cùng một mục. |
| **Điều khiển** | Nút có nhãn rõ. Dùng vùng chạm tối thiểu 24 × 24 CSS px cho các nút điều khiển độc lập. Ưu tiên 44 × 44 CSS px cho nút thường dùng trên điện thoại. Hiện viền focus và giữ phần tử có focus trong tầm nhìn khi có thanh cố định. Liên kết trong nội dung có gạch chân để dễ nhận ra. |

Dùng các tiêu chí tương ứng trong [WCAG 2.2](https://www.w3.org/TR/WCAG22/) để kiểm tra bố cục, tương phản, bàn phím và thông báo trạng thái.

## 7. Tải trang và bài dài

- Sinh HTML bài học từ Markdown trong bước dựng site. Khi tắt JavaScript, người học vẫn đọc được nội dung, chọn mã thủ công và mở liên kết trong bài hoặc lộ trình.
- Tải JavaScript dành cho tìm kiếm và chỉ mục khi người học mở **Tìm bài**. Tải ảnh dưới vùng nhìn đầu tiên khi cần và dành sẵn chỗ theo kích thước ảnh để bố cục ổn định. Chỉ tải PDF khi người học mở liên kết tải.

## 8. Kiểm tra trước khi đưa giao diện vào sử dụng

- [ ] **Điều hướng.** Nút **Bắt đầu học** mở bài 0.1. Mục chỉ có đề cương hiện **Chưa có bài**. Sau 3.13 mở được bài kiểm tra đầu ra. Liên kết từ một bài CV tới `#cv5` mở đúng mục trong lộ trình.
- [ ] **Tìm kiếm.** `2.5` và `2.05` đưa cùng bài lên đầu. `danh gia phan loai` tìm được bài có tiêu đề tiếng Việt có dấu. Kiểm tra truy vấn không có kết quả và tình huống tải chỉ mục thất bại.
- [ ] **Định dạng.** Đối chiếu bài mở đầu, bài có công thức, bài Colab nhiều ô và một bài dự án với nguồn. Kiểm tra tiếng Việt, ảnh, mục lục, thứ tự ô, kết quả mẫu và mã sau khi sao chép.
- [ ] **Đáp án.** Bài kiểm tra mặc định thu gọn đáp án. Mở được một liên kết vào tiêu đề nằm bên trong mục đó. A1 của Project 2.19 vẫn mở khi truy cập từ lộ trình.
- [ ] **PDF.** Kiểm tra ba trường hợp có bản hiện hành, chỉ có bản cũ và thiếu PDF. Nhãn và liên kết ở trang bài học khớp danh mục tài liệu.
- [ ] **Màn hình và thiết bị hỗ trợ.** Kiểm tra ở 320 CSS px và trên màn hình rộng. Nội dung chính đọc được theo chiều dọc, vùng rộng cuộn riêng khi cần. Dùng bàn phím và trình đọc màn hình để kiểm tra thứ tự focus, khả năng đóng menu, nút mở đáp án, trạng thái tìm kiếm và thông báo sao chép.
- [ ] **Tải bài dài.** Mở bài với cache trống và kiểm tra chỉ mục tìm kiếm chưa được tải trước khi mở **Tìm bài**. Tắt JavaScript và thử đọc bài, chọn mã thủ công và chuyển sang bài khác qua lộ trình.
