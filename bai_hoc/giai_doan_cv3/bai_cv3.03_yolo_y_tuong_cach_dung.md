# Bài CV3.3 – YOLO: ý tưởng và cách dùng

> **CV3 · 2 buổi** · Buổi 1 đọc luồng xử lý và tọa độ. Buổi 2 chạy YOLO11n trên ảnh thật và khảo sát ngưỡng.

## Sau bài này bạn có thể

- Giải thích cách detector một giai đoạn tạo ứng viên từ nhiều vị trí trên bản đồ đặc trưng.
- Theo dõi ảnh qua resize, padding và chuyển hộp về ảnh gốc.
- Nạp YOLO11n, chạy suy luận và đọc hộp, lớp, điểm.
- Thử confidence, IoU của NMS và kích thước ảnh theo mục tiêu cụ thể.

## Ôn nhanh

CV2.1 đọc tensor CNN. CV3.1 đổi hộp giữa các hệ tọa độ. CV3.2 phân biệt confidence, IoU lọc trùng và IoU chấm.

## Tình huống thực tế

Bạn đưa ảnh một xe buýt vào chương trình. Ảnh gốc đứng dọc, tensor của mạng nhỏ hơn. Chương trình vẽ một hộp đúng vị trí trên ảnh gốc. Để sửa khi hộp bị kéo lệch, bạn cần biết ai đã đổi kích thước và ai đã đổi hộp về.

## Trực giác

Một lượt nhìn tạo nhiều gợi ý vị trí và loại vật. Các gợi ý đến từ bản đồ đặc trưng ở nhiều mức chi tiết. Hậu xử lý chọn những hộp đáng giữ rồi đưa chúng về hệ tọa độ của ảnh người dùng nhìn thấy.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| One-stage detector | Detector một giai đoạn | Dự đoán lớp và vị trí trực tiếp từ các bản đồ đặc trưng. |
| Backbone · Neck · Head | Thân · phần kết hợp đặc trưng · đầu dự đoán | Trích nét, kết hợp nhiều mức và sinh điểm cùng vị trí hộp. |
| Letterbox | Đổi kích thước có đệm | Thu đều hai chiều rồi thêm biên để giữ tỉ lệ ảnh. |
| Inference | Suy luận | Dùng trọng số đã học để tạo kết quả trên ảnh mới. |
| Class ID | Mã lớp | Số nguyên dùng tra tên lớp trong results.names. |

### Từ CNN phân loại đến detector

CNN phân loại của CV2.6 nén bản đồ thành điểm toàn ảnh. Detector giữ thông tin vị trí lâu hơn. Head đọc bản đồ và tạo nhiều ứng viên. Bản đồ dày giúp biểu diễn vật nhỏ, bản đồ thưa bao quát vùng rộng hơn. Cách sinh hộp, biểu diễn điểm và lọc kết quả thay đổi theo đời YOLO. Bài báo YOLO gốc mô tả tư tưởng dự đoán trực tiếp từ ảnh. Trong thực hành, ta đọc API của **YOLO11n** để biết chính xác trường đầu ra. [Bài báo YOLO gốc](https://arxiv.org/abs/1506.02640) · [Tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11/)

Checkpoint `yolo11n.pt` dùng các lớp COCO. Một lớp riêng như nắp xanh có thể cần nhãn và huấn luyện lại ở CV3.4. Chạy ảnh thật giúp thấy detector trả nhiều hộp chứ không chỉ một nhãn. Điểm confidence là điểm xếp hạng của hộp dự đoán. Muốn biết nó có phản ánh xác suất đúng hay không cần đánh giá riêng trên dữ liệu đích.

### Đưa tọa độ qua khung có đệm

Trong ví dụ dùng đích vuông 320 × 320, ảnh rộng 640 cao 360 được thu với `s=min(320/640,320/360)=0,5`. Ảnh thu còn 320 × 180. Nếu đặt giữa khung, đệm trên `p_y=70` pixel, đệm trái `p_x=0` pixel. Tọa độ nguồn `(x,y)` qua `x′=sx+p_x` và `y′=sy+p_y`. Điểm `(400,100)` thành `(200,120)`. Muốn đổi lại, trừ đệm rồi chia cho s. `s` không có đơn vị, các tọa độ và đệm dùng pixel. Cấu hình thực tế có thể chọn đệm chữ nhật tối thiểu theo stride. Đọc shape hoặc siêu dữ liệu khi tự xuất mô hình. `Results.boxes.xyxy` của API dưới đã ở hệ pixel ảnh gốc.

### Ba điều chỉnh khi suy luận

- `conf` là ngưỡng nhận điểm. Tăng ngưỡng thường giảm số hộp. So thêm vật bỏ sót.
- `iou` là ngưỡng cho NMS trong lần predict, điều khiển loại hộp chồng. Giá trị này không đặt ngưỡng IoU để chấm mAP.
- `imgsz` là kích cỡ đầu vào mục tiêu. Giá trị lớn có thể giữ thêm chi tiết vật nhỏ và tăng chi phí tính. Đo trên cùng ảnh, cùng thiết bị và cùng ngưỡng trước khi kết luận.

Dùng `image BGR` khi đọc bằng OpenCV và đưa mảng NumPy thẳng vào Ultralytics. Khi vẽ bằng Matplotlib, đổi ảnh sang RGB. Lần suy luận đầu có thể gồm bước chuẩn bị mô hình, nên đừng suy ra độ trễ ổn định từ một ảnh đầu.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Mỗi ô ghi rõ dữ liệu và bước cần chạy trước.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "ultralytics==8.3.203" matplotlib
```

### Ô 1 – Nạp ảnh mẫu và trọng số

Ô đầu tiên. Lần đầu tải weights YOLO11n khoảng 5,4 MiB từ nguồn Ultralytics. Dùng ảnh bus.jpg đi kèm gói, hoặc tải ảnh chính thức nếu bản cài thiếu. [Ảnh mẫu của Ultralytics](https://ultralytics.com/images/bus.jpg)

```python
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS

torch.set_num_threads(2)
path = Path(ASSETS) / "bus.jpg"
if not path.is_file():
    path = Path("cv3_bus.jpg")
    urlretrieve("https://ultralytics.com/images/bus.jpg", path)
image = cv2.imread(str(path))
if image is None:
    raise OSError("Không đọc được bus.jpg.")
model = YOLO("yolo11n.pt")
```

### Ô 2 – Tính thử letterbox và tọa độ ngược

Sau Ô 1 hoặc chạy riêng. Điểm ví dụ đi từ ảnh 640 × 360 đến khung vuông 320, rồi quay về ảnh gốc.

```python
width, height, target = 640, 360, 320
scale = min(target/width, target/height)
pad_x = (target-scale*width)/2
pad_y = (target-scale*height)/2
x, y = 400, 100
u, v = scale*x+pad_x, scale*y+pad_y
print("Đích:", (u, v))
print("Khôi phục:", ((u-pad_x)/scale, (v-pad_y)/scale))
```

```text
Đích: (200.0, 120.0)
Khôi phục: (400.0, 100.0)
```

### Ô 3 – Chạy YOLO và đọc đối tượng bus

Sau Ô 1. Dự đoán với confidence 0,25, NMS IoU 0,7. In kích thước ảnh nguồn, số hộp, và thông tin xe buýt. Số hộp và score có thể dao động nhỏ theo phiên bản.

```python
result = model.predict(image, imgsz=640, conf=0.25, iou=0.7,
                       classes=None, device="cpu", verbose=False)[0]
print("Cao, rộng:", result.orig_shape)
print("Tổng hộp:", len(result.boxes))
for xyxy, cls, score in zip(result.boxes.xyxy.tolist(),
                             result.boxes.cls.tolist(),
                             result.boxes.conf.tolist()):
    name = result.names[int(cls)]
    if name == "bus":
        print(name, round(score, 2), [round(x) for x in xyxy])
```

```text
Cao, rộng: (1080, 810)
Tổng hộp: 5
bus 0.94 [4, 229, 796, 728]
```

### Ô 4 – Vẽ kết quả và đo tác động của confidence

Sau Ô 3. Hình dùng kết quả gốc. Giữ cùng ảnh, cùng imgsz và NMS, so số hộp ở hai ngưỡng.

```python
annotated = result.plot()
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

for confidence in (0.25, 0.80):
    chosen = model.predict(image, imgsz=640, conf=confidence, iou=0.7,
                           classes=None, device="cpu", verbose=False)[0]
    print("Confidence:", confidence, "hộp:", len(chosen.boxes))
```

```text
Confidence: 0.25 hộp: 5
Confidence: 0.8 hộp: 4
```

## Phân tích kết quả và lỗi

Với ảnh mẫu, confidence 0,25 giữ 5 hộp, còn 0,80 giữ 4. Hộp xe buýt vẫn có điểm khoảng 0,94 và giữ ở cả hai mức. Khi hai lần chạy trả cùng số hộp, so thêm tọa độ và score trước khi kết luận đầu ra giống nhau.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Hộp lệch sau khi tự đổi kích thước | Kiểm tra hệ tọa độ trả về. Chỉ đảo resize và đệm nếu hộp còn ở lưới đã đổi. |
| Ảnh vẽ sai màu | Chuyển BGR sang RGB trước Matplotlib. |
| Sau thử classes, chỉ còn một lớp | Truyền classes=None khi quay lại thử mọi lớp trên cùng model. |
| Nhiều vật nhỏ biến mất | So imgsz và confidence trên cùng ảnh. Kiểm tra lớp có trong weights. |
| Dùng số hộp của một ảnh để kết luận chất lượng | Dùng tập có nhãn để đo TP, FP, FN và AP. |

## Ứng dụng thực tế

- Khoanh kiện và nhãn vận chuyển trong ảnh.
- Kiểm tra lớp sản phẩm có sẵn trước khi quyết định gán nhãn riêng.
- Ước lượng số vật trong một ảnh để kiểm tra tồn trên khay.

## Tóm tắt

1. YOLO sinh dự đoán vị trí và lớp trong một lượt qua mạng.
2. Đầu đặc trưng làm việc ở nhiều độ phân giải.
3. API trả hộp pixel trên ảnh gốc và kèm lớp, điểm.
4. Thử từng tham số, giữ các điều kiện khác cố định.

```text
Ảnh → letterbox → backbone / neck / head → confidence và NMS
                                                   ↓
                                  hộp pixel, lớp, điểm
```

## Trắc nghiệm

### Nhớ và hiểu

1. One-stage cho biết điều gì? **A.** Một lớp đối tượng · **B.** Trả điểm lớp và vị trí trực tiếp từ đặc trưng · **C.** Một hộp mỗi ảnh · **D.** Một epoch
2. Letterbox có mục tiêu gì? **A.** Đổi nhãn · **B.** Tăng FPS tùy ý · **C.** Giữ tỉ lệ rồi đệm · **D.** Cắt mọi vật nhỏ
3. results.names dùng làm gì? **A.** Tra tên từ ID lớp · **B.** Tra IoU chuẩn · **C.** Đọc FPS · **D.** Chọn ảnh nguồn
4. conf trong predict áp lên gì? **A.** Chiều rộng · **B.** IoU · **C.** Score dự đoán · **D.** Giá trị pixel

### Vận dụng

5. Ảnh 640 × 360 letterbox vuông 320 theo ví dụ. Đệm trên là bao nhiêu? **A.** 0 · **B.** 35 · **C.** 70 · **D.** 140
6. Tọa độ đích y′=120, đệm trên 70, scale 0,5. y nguồn là gì? **A.** 25 · **B.** 50 · **C.** 100 · **D.** 240
7. Đã có boxes.xyxy của API trên ảnh gốc. Vẽ lên ảnh gốc thế nào? **A.** Dùng trực tiếp tọa độ · **B.** Chia lại cho scale · **C.** Cộng đệm · **D.** Hoán đổi x với y
8. Muốn xem tác động riêng của conf, giữ gì? **A.** Ảnh, imgsz, NMS, thiết bị · **B.** Chỉ tên tệp weights · **C.** Đổi cả NMS lẫn imgsz · **D.** Đổi ảnh cho mỗi ngưỡng

### Phân tích

9. Mô hình COCO không có lớp nắp theo yêu cầu. Việc nào phù hợp? **A.** Đổi tên bus thành nắp · **B.** Gán lớp riêng và tinh chỉnh với dữ liệu đích · **C.** Hạ độ phân giải · **D.** Đổi FPS
10. Dùng iou=0,5 trong predict có nghĩa mAP đang chấm ở 0,5 không? **A.** Có luôn · **B.** Chỉ khi ảnh vuông · **C.** Không, predict dùng ngưỡng NMS riêng · **D.** Chỉ khi chạy GPU

## Bài tập thực hành

### Bài 1 · Lọc riêng xe buýt

Sau Ô 3. Tìm ID lớp bus trong result.names. Chạy lại với classes chứa ID đó và kiểm tra mọi hộp cùng lớp.

```python
# TODO: Tra ID theo tên và truyền classes=[id].
```

### Bài 2 · Thử hai kích cỡ trên ảnh thật

Sau Ô 3. Dùng bus.jpg, thử 320 và 640. Ghi số hộp, những lớp có thay đổi và một vật nhỏ cần xem lại.

```python
# TODO: Giữ confidence, NMS, ảnh. Tổng hợp tên lớp theo kích cỡ.
```

### Bài 3 · So kết quả qua dải confidence

Sau Ô 3. Chọn ít nhất ba ngưỡng, báo số hộp mỗi lớp và lưu vị trí của nhóm biến mất. Đề xuất điều cần đo trên tập có nhãn.

```python
# TODO: Ghi các hộp theo lớp của từng lần dự đoán và so.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| YOLO trả gì cho mỗi vật? | Hộp, lớp và điểm. |
| Letterbox giữ gì? | Tỉ lệ ảnh. |
| Đưa tọa độ về nguồn từ khung đệm? | Trừ đệm, chia scale. |
| Confidence tác động gì? | Lọc theo score. |
| IoU predict dùng cho gì? | NMS. |

## Đọc thêm và chuẩn bị bài sau

CV3.4 sẽ thêm một lớp không có trong COCO bằng bộ ảnh và nhãn riêng. [Chế độ Predict của Ultralytics](https://docs.ultralytics.com/modes/predict/)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — B mô tả luồng dự đoán. A và C giới hạn sai số lớp/hộp, D nói về train.
2. **C** — C giữ hình dạng khi đổi kích thước. A, B, D không phải mục tiêu.
3. **A** — A là ánh xạ lớp. B cần nhãn chuẩn, C và D thuộc nguồn video.
4. **C** — C là điểm để lọc. A và D là dữ liệu hình học, B có tham số riêng.
5. **C** — C cao còn 180, phần thiếu 140 chia hai. A bỏ đệm, B chia thêm, D là đệm tổng.
6. **C** — (120−70)/0,5=100. A nhân sai, B mới trừ, D chưa trừ đệm.
7. **A** — A cùng hệ tọa độ. B, C, D làm lệch hộp.
8. **A** — A giữ các yếu tố còn lại ổn định. B thiếu điều kiện, C và D đổi biến khác.
9. **B** — B học lớp mới theo nhãn. A chỉ đổi chữ, C và D không huấn luyện lớp.
10. **C** — NMS so các dự đoán, mAP so dự đoán với nhãn. A, B, D nhầm phạm vi của tham số.

### Bài 1 · Lọc riêng xe buýt

Lấy ID từ chính model để tránh phụ thuộc thứ tự lớp viết tay.

```python
bus_id = next(i for i, name in result.names.items() if name == "bus")
buses = model.predict(image, imgsz=640, classes=[bus_id],
                      device="cpu", verbose=False)[0]
assert len(buses.boxes) > 0
assert set(buses.boxes.cls.int().tolist()) == {bus_id}
print("Số xe buýt:", len(buses.boxes))
```

### Bài 2 · Thử hai kích cỡ trên ảnh thật

Các thay đổi chỉ mô tả một ảnh. Xem lại vùng vật nhỏ trước khi đổi imgsz cho cả hệ thống.

```python
from collections import Counter

for size in (320, 640):
    view = model.predict(image, imgsz=size, conf=0.25, iou=0.7,
                         classes=None, device="cpu", verbose=False)[0]
    names = Counter(view.names[int(i)] for i in view.boxes.cls.tolist())
    print(size, dict(names))
    plt.imshow(cv2.cvtColor(view.plot(), cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
```

### Bài 3 · So kết quả qua dải confidence

In các hộp để tìm lại vật biến mất ở ngưỡng cao. Với tập có nhãn, đo PR ở ngưỡng dự định dùng.

```python
for threshold in (0.25, 0.50, 0.80):
    run = model.predict(image, imgsz=640, conf=threshold,
                        classes=None, device="cpu", verbose=False)[0]
    print(threshold)
    for cls, box in zip(run.boxes.cls.tolist(), run.boxes.xyxy.tolist()):
        print(run.names[int(cls)], tuple(map(round, box)))
```
