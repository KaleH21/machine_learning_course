# Bài CV3.4 – Gắn nhãn và huấn luyện YOLO trên dữ liệu riêng

> **CV3 · 2 buổi** · Buổi 1 xác định quy ước nhãn và kiểm tra bộ ảnh. Buổi 2 huấn luyện, chấm và lưu trọng số.

## Sau bài này bạn có thể

- Viết quy ước gán lớp và xử lý vật bị che, cắt hoặc mơ hồ.
- Tạo cấu trúc ảnh, nhãn YOLO và data.yaml từ các hộp đã kiểm tra.
- Chia tập theo cảnh hoặc phiên chụp để tránh các frame gần trùng ở nhiều tập.
- Tinh chỉnh YOLO11n, chọn trọng số qua validation và đọc box mAP trên test.

## Ôn nhanh

CV3.1 đổi hộp xyxy sang tâm chuẩn hóa. CV3.2 chấm mAP. CV3.3 đọc dự đoán YOLO. CV2.5 giải thích trọng số nguồn và tinh chỉnh.

## Tình huống thực tế

Bạn cần khoanh nắp xanh trên bàn, nhưng mô hình có sẵn thiếu lớp này. Một đồng nghiệp chỉ vẽ phần nắp nhìn thấy khi bị che, người khác vẽ cả phần họ đoán bị che. Hai quy tắc tạo nhãn khác nhau. Cần thống nhất trước khi gán và trước khi chấm.

## Trực giác

Mô hình học từ những gì người gán đã khoanh. Một mẫu khó đáng giữ khi ta có thể lý giải nhãn bằng quy ước chung. Tập chấm cần giống điều kiện sử dụng, nhưng nên lấy từ buổi chụp khác để biết hệ thống còn làm được khi thay nền và ánh sáng.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Annotation | Gán nhãn | Đặt hộp khít vùng nắp xanh nhìn thấy và ghi lớp 0. |
| Negative image | Ảnh âm | Cùng bàn nhưng không có nắp xanh. |
| Group split | Chia theo nhóm nguồn | Mọi frame cùng clip nằm chung một tập. |
| Dataset YAML | Tệp cấu hình bộ ảnh | Chỉ ảnh train, val, test và tên lớp theo ID. |
| Checkpoint | Trạng thái trọng số | best.pt được chọn theo validation trong lần huấn luyện. |

### Viết quy ước trước khi chụp và gán

Trong bài có một lớp `0: nap_xanh`. Khoanh sát phần nhìn thấy. Nếu nắp bị cắt ở biên, chặn hộp vào ảnh. Nếu không thể nhận ra hoặc không thể gán nhất quán, ghi lại để xem chung hoặc bỏ cả ảnh khỏi lần huấn luyện. Đừng chỉ để vật đích rõ ràng không có nhãn trong khi giữ ảnh. Ảnh âm đúng nghĩa có thể giữ với tệp nhãn rỗng. Đưa nền, ánh sáng, kích thước và vật dễ nhầm vào bộ ảnh. Xem ngẫu nhiên vài ảnh có hộp chồng trực tiếp lên ảnh gốc.

Với dữ liệu thật, chia theo phiên, camera hoặc clip, rồi mới lấy frame. Ví dụ ba phiên A và B dùng train, C dùng validation, D dùng test. Nếu chia từng frame, ảnh trước và sau vài mili giây có thể gần như giống nhau. Tập mô phỏng của bài dùng ba seed độc lập và dải nền riêng cho minh họa. Seed là số khởi tạo bộ sinh số ngẫu nhiên, dùng để lặp lại một cảnh. Tách seed chỉ tạo nhóm mô phỏng, không đo được thay đổi của camera thật.

### Tệp nhãn và cây thư mục

Mỗi dòng detection YOLO có `class cx cy w h`. `class` là ID nguyên bắt đầu từ 0. Bốn số sau là tâm và kích thước đã chia theo rộng hoặc cao ảnh. Ví dụ hộp `(20,10,60,30)` trên ảnh 100 × 50 cho tâm `(40,20)`, rộng 40, cao 20. Dòng nhãn là `0 0.4 0.4 0.4 0.4`. Kiểm tra hộp có diện tích dương, nằm trong ảnh và có đúng file stem (tên trước phần mở rộng) của ảnh. Nếu ảnh chỉ có nền thì ghi tệp nhãn rỗng. Kiểm tra cả tọa độ hai góc sau khi đổi ngược, vì bốn số nằm trong 0–1 vẫn có thể mô tả hộp vượt biên. [Định dạng dataset detection của Ultralytics](https://docs.ultralytics.com/datasets/detect/)

```text
cv3_caps_data/
  caps.yaml
  images/train, images/val, images/test
  labels/train, labels/val, labels/test
cv3_caps_best.pt
```

### Huấn luyện và kiểm định

Bắt đầu từ YOLO11n pretrained và dùng `imgsz=128` để thí nghiệm nhanh. `batch` là số ảnh tối đa mỗi bước, chẳng hạn 36 ảnh với batch 8 cho 5 lượt khi giữ batch cuối và chưa dùng các xử lý đặc biệt của trainer. `epochs` là số lượt qua tập train. `best.pt` lấy từ chỉ số validation nội bộ, `last.pt` là trạng thái cuối. Gọi `val(split="test")` sau khi chốt cấu hình. Nếu test đã tác động lựa chọn, dùng tập khác để chấm cuối. Với batch nhỏ và ảnh mẫu, điểm cao chỉ cho biết mức khớp với điều kiện mô phỏng.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Mỗi ô ghi rõ dữ liệu và bước cần chạy trước.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "ultralytics==8.3.203" scikit-image matplotlib
```

### Ô 1 – Chuẩn bị thư viện và quy ước

Ô đầu tiên. Dùng seed 34, ảnh 128 × 128 và một lớp nắp xanh. Notebook tạo dữ liệu trong cv3_caps_data.

```python
from pathlib import Path
from shutil import copy2

import cv2
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
from ultralytics import YOLO

torch.set_num_threads(2)
size = 128
root = Path("cv3_caps_data").resolve()
plan = {"train": (36, 34, 32), "val": (12, 35, 45), "test": (12, 36, 25)}
blue = (230, 115, 25)
```

### Ô 2 – Tạo ảnh mô phỏng, hộp và dòng nhãn

Sau Ô 1. Mỗi cảnh có từ 0 đến 2 nắp. Nền, vị trí và kích thước nắp thay đổi giữa mẫu. Tọa độ phải/dưới của hộp là cận ngoài.

```python
def label_line(box, width, height):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Hộp không hợp lệ.")
    values = ((x1+x2)/(2*width), (y1+y2)/(2*height),
              (x2-x1)/width, (y2-y1)/height)
    return "0 " + " ".join(f"{value:.6f}" for value in values)

def scene(rng, background, count):
    noise = rng.integers(-5, 6, (size, size, 1), dtype=np.int16)
    pixels = np.clip(noise + background, 0, 255).astype(np.uint8)
    frame = np.repeat(pixels, 3, axis=2)
    cv2.rectangle(frame, (5, 5), (17, 12), (40, 80, 150), -1)
    boxes = []
    # Hai nắp dùng hai miền x rời, nên hộp mẫu không dính nhau.
    lanes = (range(24, 47), range(81, 105))
    if rng.integers(2):
        lanes = lanes[::-1]
    for lane in lanes[:count]:
        x, y = int(rng.choice(lane)), int(rng.integers(25, 104))
        radius = int(rng.integers(12, 18))
        cv2.circle(frame, (x, y), radius, blue, -1)
        cv2.circle(frame, (x, y), radius-3, (200, 100, 20), 1)
        boxes.append((x-radius, y-radius, x+radius+1, y+radius+1))
    return frame, boxes

print(label_line((20, 10, 60, 30), 100, 50))
```

```text
0 0.400000 0.400000 0.400000 0.400000
```

### Ô 3 – Ghi cây dữ liệu và kiểm tra mỗi nhãn

Sau Ô 2. Tạo ảnh JPEG và TXT tương ứng. Ảnh âm xuất hiện định kỳ. So số ảnh và số đối tượng để phát hiện thiếu nhãn.

```python
for split, (count, seed, base) in plan.items():
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    total = 0
    for i in range(count):
        n = 0 if i % 9 == 0 else 1 + i % 2
        frame, boxes = scene(rng, base + i % 12, n)
        stem = f"{split}_{i:03d}"
        if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame):
            raise OSError(stem)
        lines = [label_line(box, size, size) for box in boxes]
        target = label_dir / f"{stem}.txt"
        target.write_text("\n".join(lines), encoding="utf-8")
        total += len(lines)
    print(split, "ảnh:", count, "hộp:", total)

config = {"path": root.as_posix(), "train": "images/train",
          "val": "images/val", "test": "images/test", "names": {0: "nap_xanh"}}
config_path = root / "caps.yaml"
config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
```

```text
train ảnh: 36 hộp: 48
val ảnh: 12 hộp: 15
test ảnh: 12 hộp: 15
```

### Ô 4 – Vẽ nhãn đã đọc từ đĩa

Sau Ô 3. Đổi lại tọa độ pixel để xác nhận thứ tự tâm, rộng và cao. Hình cần thấy hộp ôm vật màu xanh, không ôm miếng nền cam.

```python
def decode(line, width, height):
    label, cx, cy, w, h = map(float, line.split())
    x1, x2 = (cx-w/2)*width, (cx+w/2)*width
    y1, y2 = (cy-h/2)*height, (cy+h/2)*height
    eps = 0.001  # Cho phép sai số nhỏ do ghi sáu chữ số thập phân.
    if label != 0 or not (-eps <= x1 < x2 <= width+eps
                          and -eps <= y1 < y2 <= height+eps):
        raise ValueError(f"Nhãn không hợp lệ: {line}")
    return tuple(map(round, (x1, y1, x2, y2)))

for split in plan:
    images = sorted((root / "images" / split).glob("*.jpg"))
    labels = sorted((root / "labels" / split).glob("*.txt"))
    assert {p.stem for p in images} == {p.stem for p in labels}
    for label in labels:
        for line in label.read_text(encoding="utf-8").splitlines():
            decode(line, size, size)

sample = cv2.imread(str(root / "images" / "train" / "train_001.jpg"))
text = (root / "labels" / "train" / "train_001.txt").read_text()
for line in text.splitlines():
    x1, y1, x2, y2 = decode(line, size, size)
    cv2.rectangle(sample, (x1, y1), (x2-1, y2-1), (0, 255, 0), 1)
plt.imshow(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

### Ô 5 – Tinh chỉnh YOLO11n và lưu best.pt

Sau Ô 4. Lần đầu cần mạng để tải YOLO11n. Chạy 12 epoch trên bộ ảnh nhỏ. Mặc định dùng CPU để tái tạo kết quả mẫu. Nếu dùng runtime có GPU, có thể đặt device=0 và ghi lại cấu hình. Trainer in log riêng.

```python
device = "cpu"
model = YOLO("yolo11n.pt")
model.train(
    data=str(config_path), imgsz=128, epochs=12, batch=8,
    device=device, seed=34, workers=0, plots=False, amp=False,
    project="cv3_caps_runs", name="caps", optimizer="AdamW",
    lr0=0.003, lrf=0.2, mosaic=0, translate=0.05, scale=0.10,
    hsv_h=0.02, hsv_s=0.2, hsv_v=0.2
)
checkpoint = Path("cv3_caps_best.pt")
copy2(model.trainer.best, checkpoint)
print("Đã lưu:", checkpoint.name)
```

### Ô 6 – Chấm best.pt trên ảnh test đã chốt

Sau Ô 5. Chỉ dùng ảnh trong split test. Hai chỉ số có thể dao động theo runtime. Giữ cv3_caps_best.pt để dùng ở CV3.6.

```python
best_model = YOLO(str(checkpoint))
metrics = best_model.val(
    data=str(config_path), split="test", imgsz=128, batch=8,
    device=device, workers=0, plots=False, verbose=False,
    project="cv3_caps_runs", name="caps_test"
)
print(f"Test mAP50: {metrics.box.map50:.3f}")
print(f"Test mAP50-95: {metrics.box.map:.3f}")
```

```text
Test mAP50: 0.995
Test mAP50-95: 0.995
```

## Thay bằng ảnh bạn tự chụp

Tạo thư mục riêng theo cùng cây. Chốt tên lớp nap_xanh, chia clip hoặc phiên chụp trước rồi trích ảnh. Dùng nhãn cùng tên ảnh, vẽ lại ít nhất vài ảnh mỗi tập. Tạo YAML mới với đường dẫn gốc, ba split và bảng names. Đặt `config_path = Path("bo_anh_cua_ban/caps.yaml")` trước Ô 5. Dùng kích cỡ đủ thấy nắp trên ảnh thật. Khi thay bộ ảnh, ghi checkpoint sang một tên riêng để giữ khả năng chạy ví dụ mô phỏng ở CV3.6.

## Phân tích kết quả và lỗi

Tập test mô phỏng có 12 ảnh và 15 hộp chuẩn. Hai lần chạy CPU cho mAP50 khoảng 0,995 và mAP50–95 dao động từ 0,929 đến 0,995. Các chỉ số này tổng hợp theo thứ hạng. Để chuyển sang video, cần xem thêm score thực tế tại ngưỡng dự định dùng. Bài CV3.6 thử việc đó trên một clip riêng.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Trainer báo không tìm thấy ảnh | Kiểm tra path trong YAML và đường dẫn tương đối mỗi split. |
| Vẽ lại nhãn thấy hộp kéo méo | Đọc thứ tự cx, cy, w, h và kiểm tra mẫu số theo trục. |
| Validation cao trên video nhưng ảnh mới kém | Kiểm tra các frame gần trùng có nằm ở hai tập. Chia lại theo phiên. |
| Cả ảnh trống vẫn nhiều hộp | Bổ sung ảnh âm và xem lỗi tại confidence dự định sử dụng. |
| mAP50 tốt, mAP50-95 giảm rõ | Xem các hộp nhỏ hoặc lệch mép. Kiểm tra độ nhất quán của nhãn. |

## Ứng dụng thực tế

- Khoanh nắp trên khay khi màu vật, nền và ánh sáng thay đổi.
- Phát hiện gioăng hoặc bu lông theo lớp mà mô hình tổng quát chưa có.
- Kiểm tra sản phẩm đóng gói qua ảnh từ các phiên sản xuất khác nhau.

## Tóm tắt

1. Quy ước nhãn ảnh hưởng trực tiếp cả học và chấm.
2. Nhãn YOLO dùng lớp và tâm–kích thước chuẩn hóa.
3. Chia theo nguồn trước, kiểm tra bằng ảnh vẽ nhãn.
4. Chọn checkpoint bằng validation rồi chấm test.

```text
Quy ước → chia theo phiên → ảnh + nhãn → vẽ kiểm tra
        → huấn luyện → best.pt theo validation → test
```

## Trắc nghiệm

### Nhớ và hiểu

1. Dòng nhãn YOLO detection bắt đầu bằng gì? **A.** Chiều rộng ảnh · **B.** ID lớp · **C.** Điểm dự đoán · **D.** FPS
2. Ảnh âm hợp lệ chứa gì? **A.** Vật đích rõ nhưng bị quên gán · **B.** Không có vật đích · **C.** Chỉ điểm confidence · **D.** Hai YAML
3. Chia clip theo phiên để tránh gì? **A.** Lỗi thứ tự RGB · **B.** Khác số kênh · **C.** Rò rỉ ảnh gần trùng · **D.** Thiếu padding
4. best.pt được chọn theo tập nào? **A.** Test cuối · **B.** Validation · **C.** Ảnh camera mới bất kỳ · **D.** Bất kỳ mẫu train nào

### Vận dụng

5. Tâm (40,20) trên ảnh 100 × 50 thành gì? **A.** 0,4 và 0,4 · **B.** 0,4 và 0,2 · **C.** 0,8 và 0,2 · **D.** 40 và 20
6. Hộp xyxy (20,10,60,30) trên 100 × 50 có rộng, cao chuẩn hóa gì? **A.** 0,6 và 0,6 · **B.** 0,4 và 0,4 · **C.** 0,4 và 0,2 · **D.** 20 và 40
7. Tệp nhãn nào đi cùng train_001.jpg? **A.** train_002.txt · **B.** train_001.yaml · **C.** train_001.txt · **D.** test_001.txt
8. 36 ảnh với batch 8, giữ lượt cuối, có bao nhiêu bước? **A.** 4 · **B.** 5 · **C.** 8 · **D.** 36

### Phân tích

9. Mọi trị chuẩn hóa trong 0–1 vẫn có thể sai vì sao? **A.** Tâm cộng nửa rộng có thể vượt 1 · **B.** JPEG luôn mất nhãn · **C.** Lớp 0 không hợp lệ · **D.** Không có FPS
10. Chọn tham số theo test rồi báo điểm cùng tập. Điểm có vấn đề gì? **A.** Đã mất vai trò chấm độc lập · **B.** Precision tự bằng 1 · **C.** Mô hình thành classification · **D.** Nhãn tự đổi

## Bài tập thực hành

### Bài 1 · Đổi qua lại một hộp

Sau Ô 4. Chọn một hộp nguyên sát biên. Chuyển sang một dòng và đọc lại. Thử thêm hộp có rộng bằng 0.

```python
# TODO: Xác nhận hộp hợp lệ trùng và hộp suy biến bị từ chối.
```

### Bài 2 · Gán nhãn ảnh xu thật

Sau Ô 4. Cắt một đồng từ ảnh coins và gán hộp sát phần nhìn thấy. Lưu TXT hoặc in dòng đã chuẩn hóa theo kích thước vùng cắt. [Nguồn ảnh coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
# TODO: Chọn một vùng có một đồng xu, gán hộp và vẽ lại.
```

### Bài 3 · Đo lỗi trên ảnh âm

Sau Ô 6. Chọn hai ảnh không có nắp trong validation. Chạy best.pt ở hai confidence, báo số hộp mỗi ảnh và mô tả cách chọn ngưỡng cùng ảnh có vật.

```python
# TODO: Lấy hai ảnh âm theo nội dung TXT, so hai confidence.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Ảnh âm có nhãn thế nào? | Tệp rỗng nếu ảnh không có vật đích. |
| YOLO chuẩn hóa hộp theo gì? | Rộng và cao của ảnh. |
| Cùng clip nên chia thế nào? | Giữ trong cùng tập. |
| best.pt dựa vào đâu? | Kết quả validation trong lần huấn luyện. |
| Test được dùng khi nào? | Sau khi chốt. |

## Đọc thêm và chuẩn bị bài sau

CV3.5 ghép các hộp qua thời gian. Giữ tệp cv3_caps_best.pt để dùng detector đã học trong đồ án CV3.6.

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — B là mã lớp. A dùng để chuẩn hóa, C là đầu ra, D thuộc video.
2. **B** — B giúp học nền. A là thiếu nhãn, C và D không mô tả nội dung.
3. **C** — Các ảnh gần nhau dễ trùng nội dung. A, B và D là vấn đề biểu diễn.
4. **B** — Validation dùng chọn checkpoint. A để chấm cuối, C và D chưa phải phép chấm đó.
5. **A** — Chia từng trục cho kích thước tương ứng. B chia y sai, C đổi mẫu số, D chưa chia.
6. **B** — Rộng 40 chia 100 và cao 20 chia 50. A lấy tọa độ cuối, C chia y sai, D chưa chuẩn hóa và đảo thứ tự.
7. **C** — Tên trước đuôi khớp và dùng TXT. A, D khác tên, B sai định dạng.
8. **B** — Bốn batch đủ và một batch bốn ảnh. A bỏ batch cuối, C là sức chứa, D là mẫu.
9. **A** — Cần kiểm tra cả biên tính lại. B, C, D không giải thích hình học.
10. **A** — Test đã ảnh hưởng quyết định. B, C và D không suy ra.

### Bài 1 · Đổi qua lại một hộp

Đặt biên phải bằng W là hợp lệ với quy ước cận ngoài.

```python
box = (98, 5, 128, 30)
assert decode(label_line(box, 128, 128), 128, 128) == box
try:
    label_line((4, 2, 4, 8), 128, 128)
except ValueError:
    print("Đã loại hộp rộng 0.")
```

### Bài 2 · Gán nhãn ảnh xu thật

Dùng ID 0 trong bộ ảnh xu riêng. Quy ước lớp của bộ xu độc lập với bộ nắp xanh.

```python
from skimage import data

crop = data.coins()[5:70, 12:74].copy()
h, w = crop.shape
line = label_line((8, 8, 54, 56), w, h)
x1, y1, x2, y2 = decode(line, w, h)
cv2.rectangle(crop, (x1, y1), (x2-1, y2-1), 255, 1)
print(line)
plt.imshow(crop, cmap="gray")
plt.show()
```

### Bài 3 · Đo lỗi trên ảnh âm

Ảnh âm cho thấy báo nhầm, cần đọc thêm recall trên ảnh dương để chốt.

```python
negatives = [
    root / "images" / "val" / (p.stem + ".jpg")
    for p in sorted((root / "labels" / "val").glob("*.txt"))
    if not p.read_text().strip()
]
for score in (0.15, 0.45):
    results = best_model.predict([str(p) for p in negatives], imgsz=128,
                                 conf=score, verbose=False)
    print(score, [len(item.boxes) for item in results])
```
