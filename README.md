# Giáo trình Machine Learning tiếng Việt

Website React dựng sẵn HTML cho trang chủ, lộ trình, bài học, dự án và tài liệu. React tải nội dung khi bấm liên kết nội bộ để chuyển trang mà không tải lại tài liệu. Nội dung lấy từ `lo_trinh.md` và các bài Markdown trong `bai_hoc/`. Các bài vẫn đọc được khi tắt JavaScript. Tiến độ lưu trong trình duyệt.

## Chạy cục bộ

Cần Node.js 22 trở lên và npm. Từ thư mục gốc của repository, chạy các lệnh sau.

```powershell
npm ci
npm run dev
```

Mở `http://127.0.0.1:4173/`. `npm run dev` dựng lại website rồi phục vụ kết quả. Chạy lại lệnh sau khi sửa nguồn. Có thể dùng `npm run preview` để xem bản dựng sẵn trong `dist/`.

## Xuất lên static hosting

```powershell
npm run build
```

Đưa toàn bộ nội dung `dist/` lên hosting hỗ trợ `index.html` trong thư mục. Giữ các URL có dấu `/` cuối đường dẫn, ví dụ `/bai-hoc/2.5/`. Các liên kết và tài nguyên dùng đường dẫn tương đối, nên bản xuất dùng được ở gốc tên miền hoặc trong một thư mục con. Dịch vụ hosting chỉ cần phục vụ tệp tĩnh.

### Deploy lên Vercel

Đưa mã nguồn lên Git, nhập repository vào Vercel và giữ **Root Directory** ở thư mục gốc. Tệp `vercel.json` cấu hình Vercel cài dependencies, chạy `npm run build -- --vercel` và phục vụ `dist/`. Bấm **Deploy** để tạo bản triển khai từ mã nguồn.

Bản dựng Vercel dùng đường dẫn từ gốc và URL không có dấu `/` cuối, ví dụ `/bai-hoc/0.2`. Để xem cách điều hướng này ở máy cục bộ, chạy `npm run build -- --vercel` rồi `npm run preview -- --vercel`.

Để xuất bản bài, khai báo mã và thứ tự trong `lo_trinh.md` rồi đặt tệp có H1 trong `bai_hoc/`, theo mẫu tên tệp `bai_<mã>_<tên>.md`. Bước dựng dừng khi gặp hai tệp có cùng mã chuẩn hóa hoặc liên kết nội bộ trỏ tới đích chưa được xuất bản hay fragment không tồn tại.

Tài nguyên chọn xuất bản nằm trong `website/resources.json`. Mục PDF bài học cần mã bài, đường dẫn và SHA-256 của PDF. Thêm `sourceSha256` từ đúng tệp Markdown dùng để tạo PDF hiện hành. Nếu cung cấp bản cũ, ghi `olderVersion` đã xác minh. Bản 2.5 đang cung cấp là PDF xuất ngày 10/11/2026, trước lần sửa quy trình chia dữ liệu trong Markdown hiện tại.

## Kiểm thử trình duyệt

```powershell
npm run build
npm run test:website
```

Kiểm thử tự tìm Chrome, Edge hoặc Chromium ở các đường dẫn cài đặt phổ biến. Đặt `BROWSER_PATH` tới tệp thực thi của Chromium nếu cài ở nơi khác. Bộ kiểm thử chạy trên bản xuất thật, sau đó dùng một bản sao nguồn tạm có hai bài NLP thử nghiệm để kiểm tra lịch sử học riêng của hai nhánh, trùng mã và liên kết hỏng. Bản xuất trong `dist/` chỉ dùng nội dung thật.
