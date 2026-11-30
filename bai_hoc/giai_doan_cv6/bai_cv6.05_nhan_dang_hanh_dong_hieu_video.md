# Bài CV6.5 – Nhận dạng hành động và hiểu video

> **CV6 · 2 buổi** · Buổi 1 thử lấy mẫu và đo luồng quang học. Buổi 2 đọc tensor CNN 3D và kiểm tra dự đoán clip.

## Mục tiêu bài học

Sau bài này bạn có thể:

- So lấy mẫu thưa với dày trên một hành động ngắn.
- Đọc chiều và đơn vị của optical flow.
- So CNN 3D với attention theo thời gian và chạy mô hình clip đã học.

## Ôn nhanh kiến thức cần có

Ôn video ở CV1.6, tracking ở CV3.5, CNN ở CV2.1 và token trong CV6.1.

## Mở đầu

Hai đoạn video chứa cùng những ảnh bàn tay và nắp hộp. Một đoạn mở nắp, đoạn còn lại ghép các ảnh theo thứ tự ngược. Một frame đơn lẻ khó cho biết hành động nào đang xảy ra.

## Trực giác

Một cuốn sách lật tay có thể kể hai chuyện tùy chiều lật. Nếu bỏ quá nhiều trang, chuyển động nhanh biến mất hoặc trông như nhảy cóc. Cần biết cả thứ tự và thời gian giữa các trang.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Frame sampling | Lấy mẫu khung hình | Chọn khung theo số bước hoặc thời gian thực. | Lấy một khung mỗi 0,1 giây. |
| Optical flow | Luồng quang học | Vectơ dịch biểu kiến giữa hai frame. | Điểm đi (3,−1) px. |
| 3D CNN | Tích chập ba chiều | Kernel trượt theo thời gian và không gian. | Kernel 3 × 3 × 3 trộn ba frame lân cận. |
| Temporal attention | Chú ý theo thời gian | Token ở thời điểm này trao đổi thông tin với thời điểm khác. | Đối chiếu trước và sau khi mở nắp. |
| Action recognition | Nhận dạng hành động | Gán nhãn hành động cho clip theo giao thức. | “Mở hộp”. |

### Lấy mẫu, chuyển động và ngữ cảnh

Với clip đều F FPS và lấy mỗi s frame, khoảng thời gian là $\Delta t=s/F$ giây. Chẳng hạn 30 FPS và s=3 cho 0,1 s. Flow từ (12,20) đến (15,19) là (+3,−1) px giữa hai frame đã chọn. Tốc độ biểu kiến ngang là 3/0,1=30 px/s. Flow có thể nhiễu ở mép ảnh, vùng trơn và khi ánh sáng đổi. Camera quay cũng tạo flow. Để đọc tốc độ vật lý cần thêm hình học và thời gian ghi đúng.

| Phương pháp | Đầu vào | Đọc được | Giới hạn |
|---|---|---|---|
| Một frame hoặc trung bình frame | Ảnh rời | Bối cảnh tĩnh | Trung bình không lưu thứ tự. |
| Optical flow | Cặp frame | Chuyển động tương đối | Camera rung và che khuất làm sai. |
| CNN 3D | Clip theo thứ tự | Mẫu chuyển động cục bộ | Cửa sổ thời gian và stride chi phối phạm vi. |
| Attention theo thời gian | Chuỗi token video | Quan hệ xa giữa các thời điểm | Đòi mã vị trí và có thể tốn bộ nhớ. |

CNN 3D trong PyTorch nhận [N,C,T,H,W]. Transform của trọng số TorchVision R3D nhận [T,C,H,W] hoặc [N,T,C,H,W] và đưa kênh ra trước thời gian. Nếu toàn bộ T frame mỗi frame có P token, attention dày trên mọi token tạo $(TP)^2$ cặp mỗi đầu. T=8, P=16 cho 128 token và 16.384 cặp. Có thể tách attention không gian và thời gian để giảm chi phí. [TorchVision R3D-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.video.r3d_18.html)

## Thực hành Colab

### Ô 1 – Đảo thứ tự và thử stride

Python chuẩn. Mô phỏng tâm vật theo x trong 8 frame, gồm đoạn đổi hướng nhanh.

```python
positions = [2, 2, 3, 7, 3, 3, 2, 2]


def steps(series):
    return [b - a for a, b in zip(series, series[1:])]


def sampled(series, stride):
    return series[::stride]


print(steps(positions))
print(steps(positions[::-1]))
print(sampled(positions, 2), steps(sampled(positions, 2)))
```

```text
[0, 1, 4, -4, 0, -1, 0]
[0, 1, 0, 4, -4, -1, 0]
[2, 3, 3, 2] [1, 0, -1]
```

### Ô 2 – Đo flow trên ảnh tự tạo

Cần NumPy và OpenCV. Tạo một ô hoa văn có góc rồi dịch nó (3,−1) pixel. Không dùng ngẫu nhiên.

```python
import cv2 as cv
import numpy as np

first = np.zeros((64, 64), np.uint8)
first[24:40, 24:40] = 220
transform = np.float32([[1, 0, 3], [0, 1, -1]])
second = cv.warpAffine(first, transform, (64, 64))
p = np.float32([[[24, 24]], [[39, 39]]])
q, good, _ = cv.calcOpticalFlowPyrLK(first, second, p, None)
if q is None or good is None or not good.any():
    raise ValueError("Không theo dõi được góc")
motion = (q - p).reshape(-1, 2)[good.ravel() == 1]
print(np.median(motion, axis=0).round(2).tolist())
```

```text
[3.0, -1.0]
```

### Ô 3 – Chuẩn bị clip theo thời gian thực

Chạy sau ô 2. Nếu thư mục có action.avi, dùng video đó. Nếu chưa có, ô sẽ tải đoạn Megamind mẫu của OpenCV. Mỗi mục tiêu thời gian lấy frame gần nhất theo FPS danh nghĩa. Nếu video ngắn, cần chọn đoạn khác hoặc giảm số frame. Ví dụ dành cho video có FPS cố định. [Video mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/Megamind.avi)

```python
from pathlib import Path
from urllib.request import urlretrieve

import torch


def read_clip(filename, count=16, sampling_fps=15):
    cap = cv.VideoCapture(filename)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise ValueError("Cần video có FPS hợp lệ")
        indices = [round(i * fps / sampling_fps) for i in range(count)]
        frames, pos = [], -1
        frame = None
        for target in indices:
            while pos < target:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Video quá ngắn cho số frame yêu cầu")
                pos += 1
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
        return torch.stack(frames), fps
    finally:
        cap.release()


path = Path("action.avi")
if not path.is_file():
    base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
    urlretrieve(base + "Megamind.avi", path)
clip_frames, source_fps = read_clip(str(path))
print(tuple(clip_frames.shape), round(source_fps, 3))
```

```text
(16, 3, 528, 720) 23.976
```

### Ô 4 – So điểm của clip nguyên và đảo chiều

Sau ô 3. Cần TorchVision. Tải trọng số Kinetics của R3D-18. Dùng cùng mô hình và transform cho hai clip, đảo sau khi lấy mẫu. Nhãn trả là ứng viên của Kinetics. Video bất kỳ có thể nằm ngoài tập lớp.

```python
from torchvision.models.video import R3D_18_Weights, r3d_18

weights = R3D_18_Weights.DEFAULT
prepare = weights.transforms()
device = "cuda" if torch.cuda.is_available() else "cpu"
net = r3d_18(weights=weights).to(device).eval()
labels = weights.meta["categories"]

views = torch.stack([prepare(clip_frames),
                     prepare(clip_frames.flip(0))]).to(device)
with torch.inference_mode():
    output = net(views)
print(tuple(views.shape), tuple(output.shape))
for row in output:
    ids = row.topk(3).indices.tolist()
    print([labels[i] for i in ids])
```

```text
(2, 3, 16, 112, 112) (2, 400)
['giving or receiving award', 'whistling', 'dying hair']
['whistling', 'giving or receiving award', 'fixing hair']
```

Đoạn Megamind kiểm tra cách chạy và cho thấy top 3 đổi khi đảo thứ tự. Để tính độ chính xác, cần clip có nhãn và lớp phù hợp với đầu ra Kinetics.

## Lỗi thường gặp

- Lấy mỗi ba frame ở hai video khác FPS rồi xem là cùng khoảng thời gian. Ghi timestamp hoặc quy đổi theo giây.
- Đọc BGR như RGB trước khi đưa vào transform. Dùng cv.cvtColor và so một frame gốc.
- Tách frame của cùng video qua train/test. Chia theo video hoặc nhóm nguồn rồi lấy mẫu.

## Ứng dụng thực tế

- Tìm đoạn thao tác trong video hướng dẫn kỹ thuật.
- Tóm tắt đoạn luyện tập thể thao có thay đổi động tác.

## Tóm tắt

- Thứ tự và tốc độ lấy mẫu thay đổi thông tin hành động.
- Flow đo dịch biểu kiến, CNN 3D và attention học từ nhiều frame.
- Chấm theo clip và giữ nguồn video độc lập.

```text
Video → mẫu theo thời gian → frame hoặc flow → CNN 3D / attention → nhãn clip
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Flow mô tả gì?

- A. Dịch biểu kiến giữa khung
- B. Giá trị màu tuyệt đối
- C. Nhãn cuối
- D. Tên video

**Câu 2.** CNN 3D trượt trên những chiều nào?

- A. Chỉ không gian
- B. Thời gian và không gian
- C. Batch
- D. Nhãn và file

**Câu 3.** Tại sao trung bình frame không phân biệt video đảo chiều?

- A. Đổi độ phân giải
- B. Mất FPS ngẫu nhiên
- C. Trung bình không giữ thứ tự
- D. Vì đổi nhãn

**Câu 4.** Attention thời gian làm gì?

- A. Cắt hết clip
- B. Đổi codec
- C. Đếm file
- D. Nối thông tin các thời điểm

### Vận dụng

**Câu 5.** 30 FPS, stride 3. Khoảng mẫu?

- A. 0,1 s
- B. 10 s
- C. 3 s
- D. 30 s

**Câu 6.** Điểm (12,20) sang (15,19). Flow?

- A. (−3,1)
- B. (3,−1)
- C. (27,39)
- D. (1,3)

**Câu 7.** Flow ngang 3 px trong 0,1 s. Tốc độ biểu kiến?

- A. 0,3
- B. 3
- C. 30 px/s
- D. 10

**Câu 8.** T=8, P=16, attention dày có mấy cặp?

- A. 128
- B. 16
- C. 64
- D. 16.384

### Phân tích

**Câu 9.** Camera bị rung, flow có thể phản ánh gì?

- A. Chuyển động camera lẫn vật
- B. Chỉ vật chuyển động
- C. Chỉ nhãn
- D. FPS tăng

**Câu 10.** Chia train/test theo frame từ cùng clip dễ gây gì?

- A. Thêm màu
- B. Rò rỉ nội dung lặp
- C. Giảm độ trễ chắc chắn
- D. Sửa nhãn tự động

## Bài tập thực hành

### Bài 1 – Cơ bản

Lấy mẫu positions với stride 3. Tìm giá trị lớn nhất còn thấy.

```python
stride = 3
# TODO: lấy mẫu rồi tìm đỉnh
```

### Bài 2 – Trung bình

Lấy hai clip của một nhóm hành động trong UCF101. So top 3 của R3D khi lấy khoảng 8 và 15 FPS từ cùng đoạn đầu. Ghi nhãn UCF101 tương ứng với tên Kinetics nếu có. [UCF101](https://www.crcv.ucf.edu/data/UCF101.php)

```python
target_rates = (8, 15)
# TODO: dùng read_clip trên hai video thật và báo top 3 theo tốc độ mẫu
```

### Bài 3 – Thử thách

Thiết kế tập cặp hành động thuận/ngược. Tiêu chí gồm nhóm theo video nguồn, cùng khoảng thời gian, và so dự đoán của mô hình tĩnh với mô hình theo thời gian.

```python
pairs = []
# TODO: tạo cặp video và chấm theo hai hướng
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| FPS là gì? | Số frame mỗi giây. |
| Flow có đơn vị gì? | Pixel mỗi cặp khung đang so. |
| CNN 3D nhận shape nào? | [N,C,T,H,W] trong PyTorch. |
| Vì sao lấy mẫu thưa có thể sai? | Bỏ chuyển động ngắn hoặc nhanh. |
| Chia test theo gì? | Theo video hoặc nhóm nguồn. |

## Đọc thêm và câu hỏi chuyển bài

Mô hình sinh ảnh có thể bắt đầu từ nhiễu rồi tạo ảnh theo lời nhắc như thế nào? [Sinh và chỉnh sửa ảnh bằng diffusion](bai_cv6.06_sinh_chinh_sua_anh_diffusion.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Flow mô tả độ dịch. B, C, D khác loại dữ liệu.
2. **B**. Kernel có T,H,W. A mô tả 2D, C và D không phải chiều kernel.
3. **C**. Đổi thứ tự giữ nguyên tổng. A, B, D không cần xảy ra.
4. **D**. Token có thể tham chiếu frame khác. A, B, C sai vai trò.
5. **A**. 3/30=0,1. Ba số kia đảo hoặc bỏ tỷ lệ.
6. **B**. Sau trừ trước. A đảo, C cộng, D đảo trục.
7. **C**. 3/0,1=30. A nhân, B là độ dịch, D thiếu độ dịch.
8. **D**. (8×16)². A chỉ đếm token, B và C dùng sai chiều.
9. **A**. Nền cũng dịch biểu kiến. B bỏ camera, C và D không phải flow.
10. **B**. Frame gần nhau tương tự. A, C, D không xử lý phân chia.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Khung 0,3,6 cho [2,7,2]. Đỉnh 7 còn được giữ.

```python
assert sampled(positions, stride) == [2, 7, 2]
```

#### Bài 2 – Trung bình

Giữ nguồn video và model. Do giữ 16 frame, hai tốc độ nhìn hai khoảng thời lượng khác nhau. Ghi thời lượng để không quy mọi đổi khác cho stride. Muốn giữ thời lượng, chốt đoạn thời gian rồi chọn số frame khác nhau.

#### Bài 3 – Thử thách

Dùng video mở/đóng có quan hệ đảo thứ tự. Trích nhóm frame tĩnh giống nhau để kiểm tra khả năng phân biệt hướng. Báo số cặp mà mô hình trả cùng nhãn cho hai chiều.
