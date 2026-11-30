# Bài CV1.6 – Đọc video và camera

> **CV1 · 1 buổi** · Đọc, xử lý, đo tốc độ và ghi lại từng khung hình.

## Sau bài này bạn có thể

- Đọc liên tiếp khung hình từ tệp, phân biệt lỗi mở nguồn và kết thúc vòng đọc.
- Phân biệt FPS nguồn, FPS đầu ra và tốc độ xử lý đo bằng đồng hồ.
- Ghi video có kích thước và thứ tự kênh phù hợp rồi mở lại để xác minh.
- Đọc một đoạn ngắn từ camera cục bộ và chọn cách thực hành phù hợp trên Colab.

## Ôn nhanh

1 buổi. Đọc, xử lý và ghi tệp trước. Mở lại tệp để kiểm tra nhịp phát, sau đó thử camera cục bộ nếu có.

CV1.1 đổi BGR, RGB và ảnh xám. CV1.3 tạo bản đồ cạnh. CV1.5 đọc kích thước dùng cho OpenCV.

## Tình huống thực tế

Một clip băng chuyền phát mượt nhưng bản xử lý phát nhanh gấp ba. Bạn nhận được ba con số là 12, 4 và 30 FPS. Một số là nhịp nguồn, một số là nhịp sau khi bỏ bớt frame, số còn lại đo chương trình. Gán nhầm một con số cho video ghi ra sẽ làm sai thời lượng.

## Trực giác

Video giống một xấp ảnh có nhịp lật. Mở nguồn để lấy ảnh, xử lý mỗi ảnh một lần rồi chuyển sang ảnh tiếp theo. Tốc độ lật khi xem lại là thông tin được ghi cùng tệp. Máy có thể tạo cả xấp chậm hoặc nhanh hơn nhịp đó.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Frame | Khung hình | Một ảnh BGR của băng chuyền tại một thời điểm. |
| FPS · Frames per second | Khung hình mỗi giây | 12 frame mỗi giây phát. |
| Timestamp | Mốc thời gian | Frame chỉ số 6 ở khoảng 0,5 giây khi nhịp là 12 FPS cố định. |
| Codec · Container | Bộ mã hóa/giải mã · định dạng chứa | MJPG mã hóa từng frame, AVI chứa luồng và thông tin phát. |
| Throughput | Thông lượng | Chương trình xử lý xong 30 frame mỗi giây đo thực. |

### Vòng đời luồng đọc và ghi

`VideoCapture` nhận đường dẫn tệp hoặc chỉ số thiết bị. Kiểm tra `isOpened()` khi mở nguồn. `ok, frame = cap.read()` trả cờ và ảnh. Nếu `ok` sai, dừng trước khi dùng `frame`. Với tệp, đó có thể là hết video hoặc lỗi đọc. Với camera, đó có thể là thiết bị bận hoặc mất kết nối. `CAP_PROP_FRAME_COUNT` và `CAP_PROP_FPS` do bộ triển khai media (backend) cung cấp. Giá trị có thể thiếu hoặc không phản ánh từng lần đọc, nên đếm frame thật khi cần xác minh. Luôn gọi `release()`, kể cả khi lỗi giữa chừng.

`VideoWriter` cần codec, FPS ghi và `(width, height)`. Trong bài writer màu nhận frame BGR ba kênh `uint8`. Để ghi ảnh cạnh một kênh, chuyển sang BGR trước khi ghi. Chốt kích thước từ dữ liệu đầu ra và giữ đồng nhất cho mọi frame. Một tệp có thể tồn tại dù writer đã không ghi được frame hữu ích. Hãy mở lại để thử đọc.

### Ba con số FPS

Với video nhịp cố định, thời lượng danh nghĩa `D=N/f`, trong đó `N` là số frame và `f` là số frame mỗi giây phát. Ví dụ 24 frame ở 12 FPS có `D=2 giây`. Frame chỉ số `i`, đếm từ 0, có mốc gần `t=i/f` giây với video nhịp cố định bắt đầu ở 0. Với 12 FPS, frame chỉ số 6 có `t=0,5 giây`. Nếu giữ mỗi frame thứ ba, còn 8 frame. Ghi ở 4 FPS vẫn được 2 giây, ghi ở 12 FPS còn khoảng 0,67 giây. Với video nhịp biến thiên, dùng mốc thời gian của luồng thay vì suy ra chính xác từ chỉ số.

Thông lượng `r=N/Δt` dùng thời gian chạy thực `Δt` theo giây. Nếu vòng lặp đọc, xử lý và ghi 24 frame trong 0,8 giây thì `r=30 frame/giây`. Mỗi frame nguồn 12 FPS cách nhau khoảng `1000/12≈83 ms`. Khi xử lý trực tiếp, nếu mất đều 100 ms cho mỗi frame thì nguồn có thể dồn hàng chờ hoặc làm rơi frame. Ghi FPS đầu ra theo nhịp phát mong muốn, không dùng thông lượng đo được thay thế.

### Colab và camera

Python trên Colab thông thường chạy ở máy từ xa. Camera gắn với máy người học nằm bên phía trình duyệt. Phần chính dùng file để mọi người có cùng đầu vào. Để thử camera trong Python, chạy đoạn riêng ở mục dưới trên máy có thiết bị và quyền truy cập.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các hình được tạo từ dữ liệu của bài.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib
```

### Ô 1 – Nạp thư viện và chuẩn bị thư mục

Ô đầu tiên. Hai tệp AVI của bài sẽ được tạo trong cv1_video_demo. Chạy lại sẽ ghi lại hai tệp mẫu.

```python
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

folder = Path("cv1_video_demo")
folder.mkdir(exist_ok=True)
source = folder / "nguon.avi"
output = folder / "canh.avi"
fourcc = cv.VideoWriter_fourcc(*"MJPG")
```

### Ô 2 – Tạo video nhỏ có nhịp kiểm soát được

Sau Ô 1. Dữ liệu tự tạo là 24 frame có hình sáng di chuyển trên nền tối. Mỗi frame cao 96, rộng 160. Đầu ra danh nghĩa dài 2 giây nếu codec MJPG/AVI mở được.

```python
width, height = 160, 96
writer = cv.VideoWriter(str(source), fourcc, 12.0, (width, height))
try:
    if not writer.isOpened():
        raise OSError("Không mở được writer MJPG/AVI cho video nguồn.")
    for i in range(24):
        frame = np.full((height, width, 3), 25, dtype=np.uint8)
        x = 8 + 5*i
        cv.rectangle(frame, (x, 28), (x+24, 62), (80, 210, 250), -1)
        writer.write(frame)
finally:
    writer.release()
print("Đã tạo video nguồn ở 12 FPS.")
```

```text
Đã tạo video nguồn ở 12 FPS.
```

### Ô 3 – Định nghĩa phép xử lý một frame

Sau Ô 1. Đầu vào là frame BGR. Đầu ra là ảnh cạnh ba kênh để writer màu nhận được.

```python
def edges_as_bgr(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    edges = cv.Canny(smooth, 40, 90)
    return cv.cvtColor(edges, cv.COLOR_GRAY2BGR)
```

### Ô 4 – Đọc, xử lý và ghi tuần tự

Sau Ô 2 và Ô 3. Giữ FPS nguồn và lấy kích thước đích từ frame đã xử lý đầu tiên. Thông lượng thay đổi theo máy và codec.

```python
cap = cv.VideoCapture(str(source))
writer = None
count = 0
preview = None
try:
    if not cap.isOpened():
        raise OSError(f"Không mở được {source}")
    fps = cap.get(cv.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Cần biết FPS đầu ra trước khi mở writer.")
    start = perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        processed = edges_as_bgr(frame)
        # Mở writer sau khi biết kích thước frame đã xử lý.
        if writer is None:
            h, w = processed.shape[:2]
            writer = cv.VideoWriter(str(output), fourcc, fps, (w, h))
            if not writer.isOpened():
                raise OSError(f"Không ghi được {output}")
            preview = (frame.copy(), processed.copy())
        writer.write(processed)
        count += 1
    if count == 0:
        raise OSError("Nguồn mở được nhưng không đọc được frame nào.")
    elapsed = perf_counter()-start
finally:
    cap.release()
    if writer is not None:
        writer.release()

print(f"{count} frame, {fps:g} FPS, {count/fps:g} giây danh nghĩa")
print(f"Thông lượng vòng lặp: {count/elapsed:.1f} frame/giây")
```

```text
24 frame, 12 FPS, 2 giây danh nghĩa
Thông lượng vòng lặp: <tùy máy> frame/giây
```

### Ô 5 – Xác minh tệp đầu ra và xem một cặp frame

Sau Ô 4, writer đã giải phóng và hoàn tất tệp. Đếm lại số frame giải mã được. Hình cho thấy cạnh của hình chữ nhật được giữ.

```python
def count_readable(path):
    cap = cv.VideoCapture(str(path))
    frames = 0
    try:
        if not cap.isOpened():
            raise OSError(f"Không mở được {path}")
        fps = cap.get(cv.CAP_PROP_FPS)
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            frames += 1
    finally:
        cap.release()
    return frames, fps

written, output_fps = count_readable(output)
assert written == count
assert np.isclose(output_fps, fps)
print(f"Đọc lại: {written} frame ở {output_fps:g} FPS")
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, frame, title in zip(axes, preview, ("Đầu vào", "Đã tìm cạnh")):
    ax.imshow(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

```text
Đọc lại: 24 frame ở 12 FPS
```

### Ô 6 – So nhịp nguồn với thông lượng đo lại

Sau Ô 5. Đọc cùng video ba lần và chỉ đo vòng đọc cộng phép xử lý cạnh. So trung vị của ba lần đo với FPS nguồn. Phép đo này bỏ phần ghi, nên số liệu có thể khác Ô 4.

```python
rates = []
for _ in range(3):
    cap = cv.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise OSError(f"Không mở được {source}")
        frames = 0
        started = perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            edges_as_bgr(frame)
            frames += 1
        rates.append(frames / (perf_counter() - started))
    finally:
        cap.release()

_, source_fps = count_readable(source)
print(f"FPS nguồn: {source_fps:g}")
print(f"Thông lượng đọc và xử lý: {np.median(rates):.1f} frame/giây")
```

```text
FPS nguồn: 12
Thông lượng đọc và xử lý: <tùy máy> frame/giây
```

**Tự kiểm tra.** FPS tệp mẫu là 12. Thông lượng phụ thuộc môi trường. Giải thích vì sao dùng thông lượng thay FPS khi ghi có thể làm clip bị đổi thời lượng.

## Thực hành với camera cục bộ

Chạy đoạn sau trong Python trên máy gắn webcam. Đầu vào là thiết bị số 0. Đầu ra là số frame đọc được, tối đa 30. Con số tùy thiết bị. Hàm dừng sớm nếu cơ chế đọc báo không thành công.

```python
import cv2 as cv

def read_camera(device=0, limit=30):
    camera = cv.VideoCapture(device)
    count = 0
    try:
        if not camera.isOpened():
            raise OSError("Kiểm tra thiết bị, quyền và ứng dụng đang dùng.")
        for _ in range(limit):
            ok, frame = camera.read()
            if not ok:
                break
            count += 1
            if count == 1:
                print("Frame đầu:", frame.shape, frame.dtype)
    finally:
        camera.release()
    return count

print("Số frame đọc được:", read_camera())
```

## Phân tích lỗi

| Dấu hiệu | Kiểm tra và cách sửa |
|---|---|
| Nguồn mở thất bại | Kiểm tra đường dẫn, quyền đọc và hỗ trợ codec. Trên Colab, tải file lên phiên làm việc trước. |
| Frame rỗng ở cuối | Xử lý cờ ok trước khi dùng frame. Đếm frame đọc được nếu cần phân biệt hết tệp với dừng quá sớm. |
| Video ghi 0 frame | Xác nhận writer mở được, kích thước đầu vào khớp dsize, số kênh đúng và đã release. |
| Video tua nhanh | Đo số frame giữ lại và đối chiếu FPS ghi với nhịp lấy mẫu. |
| Camera mở được nhưng đứng hoặc báo lỗi | Thử đọc vài frame có giới hạn. Kiểm tra camera có đang được ứng dụng khác giữ. |

## Ứng dụng thực tế

- Kiểm tra sản xuất xử lý từng frame để phát hiện sản phẩm sai vị trí.
- Phân tích thể thao dùng mốc thời gian để ghép kết quả với clip gốc.
- Số hóa lưu ảnh nguồn và video đã xử lý để người kiểm tra đối chiếu.

## Tóm tắt

1. Kiểm tra nguồn mở, kiểm tra từng lần đọc và giải phóng tài nguyên.
2. FPS nguồn, FPS ghi và thông lượng có vai trò khác nhau.
3. Writer cần cùng kích thước và định dạng frame xuyên suốt.
4. Đọc lại tệp xuất để xác minh.

```text
Tệp hoặc camera → mở → đọc → xử lý frame → ghi → giải phóng
                                      ↓
                              đếm frame và đo thời gian
```

## Trắc nghiệm

### Nhớ và hiểu

1. VideoCapture.read trả hai phần nào? **A.** Tên file và FPS · **B.** Cờ thành công và frame · **C.** Thời lượng và codec · **D.** Hộp và nhãn
2. Đâu là thông lượng? **A.** Frame nguồn chia thời gian xử lý thực · **B.** Chiều rộng chia chiều cao · **C.** Byte chia frame · **D.** FPS ghi từ metadata
3. Trong bài, writer màu nhận dạng mảng nào? **A.** Ảnh xám một kênh · **B.** Một đường bao · **C.** BGR ba kênh uint8 · **D.** Một số FPS
4. Vì sao dùng finally? **A.** Để tăng FPS · **B.** Để mở camera thứ hai · **C.** Để đổi codec · **D.** Để release cả khi xử lý lỗi

### Vận dụng

5. 24 frame ở 12 FPS phát bao lâu? **A.** 0,5 giây · **B.** 2 giây · **C.** 12 giây · **D.** 288 giây
6. Frame chỉ số 6 ở 12 FPS cố định có mốc gần bao nhiêu? **A.** 0,5 giây · **B.** 6 giây · **C.** 12 giây · **D.** 72 giây
7. Giữ một trong ba frame của nguồn 12 FPS. Ghi ở FPS nào để giữ thời lượng với 24 frame nguồn? **A.** 3 · **B.** 4 · **C.** 12 · **D.** 36
8. Frame có shape (96,160,3). Kích thước writer là gì? **A.** (96,160) · **B.** (160,96,3) · **C.** (160,96) · **D.** (3,96)

### Phân tích

9. Clip ghi ra tồn tại nhưng không đọc được frame. Làm gì trước? **A.** Đổi đuôi AVI thành MP4 · **B.** Tăng FPS bất kỳ · **C.** Kiểm tra writer mở, size/kênh và release · **D.** Bỏ qua vì tệp đã tồn tại
10. Camera trên laptop không mở qua cap=VideoCapture(0) trong Colab. Giải thích nào phù hợp? **A.** Python chạy từ xa, camera nằm ở máy người học · **B.** Ảnh chưa chuyển HSV · **C.** Cần sửa FPS ghi · **D.** Không thể đọc video bằng OpenCV

## Bài tập thực hành

### Bài 1 · Kiểm tra số frame đọc lại

Sau Ô 5. Dùng count_readable trên hai tệp. Tính thời lượng danh nghĩa và kiểm tra chúng bằng nhau.

```python
# TODO: Dùng count_readable, chia số frame cho FPS ở mỗi tệp.
```

### Bài 2 · Đọc một video thật

Sau Ô 5. Tự quay clip 3–5 giây có vật đi qua khung, tải lên Colab dưới tên video_thuc.mp4. Đọc số frame và FPS, giải thích nếu thông tin bị thiếu. Xem frame đầu và ảnh cạnh của nó. Nguồn dữ liệu là clip bạn vừa quay.

```python
real_path = Path("video_thuc.mp4")
# TODO: Lấy số frame và FPS. Đọc một frame, xử lý và so với ảnh gốc.
```

### Bài 3 · Bỏ frame mà giữ nhịp

Sau Ô 5. Tạo video lấy mỗi frame thứ ba từ nguồn. Tiêu chí đạt là mở lại thấy 8 frame ở 4 FPS và thời lượng danh nghĩa bằng video gốc.

```python
# TODO: Ghi các frame được chọn với FPS tương ứng nhịp lấy mẫu.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| read trả gì? | Cờ thành công và frame. |
| Khi nào release? | Khi kết thúc hoặc có lỗi. |
| Viết dsize theo thứ tự nào? | Rộng, cao. |
| 24 frame ở 12 FPS dài bao lâu? | 2 giây danh nghĩa. |
| Đo thông lượng bằng gì? | Số frame đã xử lý chia thời gian thực. |

## Đọc thêm và chuẩn bị bài sau

CV1.7 đưa bộ đếm vào từng frame. Vì sao một vật đứng yên trong 24 frame vẫn thường chỉ là một vật ngoài đời? [Đọc và ghi video với OpenCV](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — Cờ cho biết lần đọc có ảnh. A, C là metadata và D là đầu ra nhận dạng.
2. **A** — Thông lượng dùng số frame thực xử lý và đồng hồ. B là tỉ lệ, C là kích thước trung bình, D là nhịp phát.
3. **C** — Frame ở đầu vào writer là ảnh BGR. A không khớp writer màu, B là hình học, D là tham số.
4. **D** — Khối finally chạy khi rời try. A, B và C không phải tác dụng của nó.
5. **B** — Chia 24 cho 12. A lấy tỉ lệ nghịch, C dùng FPS làm thời gian, D nhân hai số.
6. **A** — Chia chỉ số cho FPS. B và C nhầm trực tiếp số đầu vào với giây, D dùng phép nhân.
7. **B** — 8 frame phát ở 4 FPS mất 2 giây. A làm dài, C làm ngắn, D còn nhanh hơn.
8. **C** — Writer nhận rộng rồi cao. A đảo thứ tự, B thêm kênh, D dùng số kênh làm rộng.
9. **C** — Các bước đó kiểm tra trực tiếp nơi ghi frame. A đổi tên không đổi mã hóa, B không giải quyết dữ liệu thiếu, D không xác minh.
10. **A** — Chỉ số thiết bị thuộc máy chạy Python. B và C không ảnh hưởng mở thiết bị. D sai vì bài đọc được tệp.

### Bài 1 · Kiểm tra số frame đọc lại

Hai tệp mẫu có 24 frame và 12 FPS nếu codec hoạt động.

```python
infos = [count_readable(path) for path in (source, output)]
durations = [n/fps for n, fps in infos]
print(infos, durations)
assert np.isclose(*durations)
```

### Bài 2 · Đọc một video thật

Dùng mốc danh nghĩa khi FPS dương. Đối chiếu trực quan xem mép cần theo dõi có xuất hiện.

```python
real_path = Path("video_thuc.mp4")
n, real_fps = count_readable(real_path)
print(n, real_fps)
if np.isfinite(real_fps) and real_fps > 0:
    print("Giây danh nghĩa:", round(n/real_fps, 2))

cap = cv.VideoCapture(str(real_path))
try:
    ok, frame = cap.read()
    if not ok:
        raise OSError("Không đọc được frame đầu.")
finally:
    cap.release()

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, image in zip(axes, (frame, edges_as_bgr(frame))):
    ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    ax.axis("off")
plt.show()
```

### Bài 3 · Bỏ frame mà giữ nhịp

Chọn chỉ số 0, 3, 6 đến 21. Chỉ số tăng ở mọi lượt đọc thành công.

```python
sparse = folder / "moi_ba_frame.avi"
cap = cv.VideoCapture(str(source))
writer = cv.VideoWriter(str(sparse), fourcc, 4.0, (width, height))
try:
    if not cap.isOpened() or not writer.isOpened():
        raise OSError("Kiểm tra nguồn và codec.")
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % 3 == 0:
            writer.write(frame)
        index += 1
finally:
    cap.release()
    writer.release()
print(count_readable(sparse))
```
