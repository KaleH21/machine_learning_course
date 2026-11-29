# Bài CV3.5 – Suy luận trên video và theo dõi đối tượng

> **CV3 · 2 buổi** · Buổi 1 xử lý tuần tự và ghép tâm. Buổi 2 giữ ID qua điểm thấp, mất frame và đổi nguồn.

## Sau bài này bạn có thể

- Phân biệt hộp từng ảnh với track kéo dài qua nhiều frame.
- Ghép các phát hiện với track cũ theo khoảng cách và giới hạn thời gian.
- Kiểm tra mất phát hiện, ID bị đổi và tác động của việc bỏ frame.
- Đọc trường ID của Ultralytics ByteTrack và giữ trạng thái theo từng luồng.

## Ôn nhanh

CV1.6 đọc video, phân biệt FPS nguồn với tốc độ xử lý. CV3.1 dùng tâm và hộp. CV3.3 trả hộp, lớp và confidence của từng ảnh.

## Tình huống thực tế

Máy thấy một nắp qua 20 frame. Tổng số hộp có thể là 20, nhưng bạn cần biết đó là cùng một vật. Khi nắp bị tay che một frame, detector có thể tạm mất hộp. Tracker cần quyết định xem hộp xuất hiện tiếp theo có thuộc ID vừa mất hay không.

## Trực giác

Hãy theo hai món đồ trên băng chuyền qua từng bức ảnh. Các món ở gần vị trí cũ nhiều khả năng tiếp tục cùng đường. Nếu hai món cắt ngang nhau, chỉ nhìn điểm gần nhất có thể bị nhầm. Một dấu mất trong chốc lát có thể được nối lại nếu thời gian ngắn và hướng đi hợp lý.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Detection | Phát hiện tại một frame | Hộp ở (20,30) tại frame thứ 4. |
| Track · Track ID | Đường theo dõi · mã theo dõi | ID 2 xuất hiện từ frame 4 đến frame 12 của một clip. |
| Data association | Ghép dữ liệu qua thời gian | Chọn hộp mới phù hợp nhất với ID cũ. |
| Occlusion | Che khuất | Một nắp tạm bị tay che kín. |
| ID switch | Đổi nhầm ID | Hai vật đi gần nhau và mã bám sang vật kia. |

### Ghép bằng tâm và vòng đời track

Với hai tâm `(x1,y1)` và `(x2,y2)`, khoảng cách Euclid là `d=sqrt((x2−x1)²+(y2−y1)²)` theo pixel. Tâm `(10,20)` tới `(13,24)` cho `sqrt(3²+4²)=5`. Tạo mọi cặp ứng viên, xếp khoảng cách từ nhỏ tới lớn, ghép nếu cả track và hộp còn rảnh, khoảng cách không vượt cận. Đây là ghép tham lam (greedy matching). Mỗi hộp mới không ghép được nhận ID mới. Track mất quá số frame cho phép thì hết hiệu lực. Ví dụ `max_age=3` cho phép ghép lần thấy mới tại frame 8 khi lần thấy cuối là frame 5. Nếu xuất hiện ở frame 9, chênh 4 vượt giới hạn.

Ghép tham lam có thể sai khi hai vật gần nhau, tốc độ thay đổi hoặc detector lẫn hộp. Bỏ frame làm cùng vật đi xa hơn giữa hai lần xử lý. Ví dụ vật di chuyển 4 px/frame thì bước nhảy ba frame tạo chênh 12 px, chưa tính nhiễu. Đổi ngưỡng theo nhịp lấy mẫu và thử trên clip có giao nhau, che khuất.

### ByteTrack giữ thêm thông tin từ hộp điểm thấp

ByteTrack ghép các track với phát hiện điểm cao trước, rồi dùng một số phát hiện điểm thấp để nối các track còn lại. Dự đoán chuyển động giúp ước lượng vị trí tiếp theo. Hộp điểm thấp không mặc nhiên khởi tạo ID mới. Nếu lọc confidence quá cao trước tracker, các hộp có thể giúp nối sẽ bị bỏ. Các ngưỡng nội bộ do cấu hình tracker đặt. [Bài báo ByteTrack](https://arxiv.org/abs/2110.06864)

Dùng `model.track(frame, persist=True, tracker="bytetrack.yaml")` khi gọi lần lượt từng frame cùng luồng. Một số frame có hộp nhưng chưa có ID, nên kiểm tra `boxes.id is None` trước khi chuyển kiểu. Dùng tracker mới khi chuyển clip hay camera. Track ID có phạm vi trong một luồng và có thể bị đổi khi mất bám, nên số ID riêng lẻ chỉ là chỉ dấu chẩn đoán. [API tracking của Ultralytics](https://docs.ultralytics.com/modes/track/)

### Đo tốc độ theo cách dùng

Video 12 FPS có khoảng `1000/12≈83` ms mỗi frame. Nếu vòng đọc, suy luận, gắn ID và ghi mất 125 ms/frame, thông lượng xấp xỉ 8 FPS. Nguồn trực tiếp có thể tích hàng chờ hoặc rơi frame. Khi xử lý file ngoại tuyến, có thể mất lâu hơn thời lượng phát và giữ đủ frame. Đo theo phạm vi thao tác rõ ràng, giữ nhịp ghi theo FPS nguồn nếu giữ toàn bộ frame.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Mỗi ô ghi rõ dữ liệu và bước cần chạy trước.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "ultralytics==8.3.203" "lap>=0.5.12" matplotlib
```

### Ô 1 – Tạo video có một frame che khuất

Ô đầu tiên. Tạo AVI MJPG tự ghi gồm 12 frame ở 12 FPS. Vật trái đi sang phải 4 px/frame và chỉ biến mất ở frame chỉ số 4.

```python
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

source = Path("cv3_tracking_demo.avi")
writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"),
                         12.0, (160, 96))
try:
    if not writer.isOpened():
        raise OSError("Không ghi được MJPG/AVI.")
    for i in range(12):
        canvas = np.full((96, 160, 3), 35, np.uint8)
        if i != 4:
            cv2.circle(canvas, (25+4*i, 30), 10, (220, 150, 20), -1)
        cv2.circle(canvas, (130-3*i, 68), 10, (220, 150, 20), -1)
        writer.write(canvas)
finally:
    writer.release()
```

### Ô 2 – Tách hai vật và đọc tâm

Sau Ô 1. Detector mẫu dựa trên màu như CV1.7. Trả các tâm từ trái sang phải. Khung chỉ có một vật khi vật trái bị che.

```python
def detect_centers(frame):
    mask = cv2.inRange(frame, (145, 85, 0), (255, 230, 115))
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    centers = []
    for contour in contours:
        if cv2.contourArea(contour) >= 80:
            x, y, w, h = cv2.boundingRect(contour)
            centers.append((x+w//2, y+h//2))
    return sorted(centers)
```

### Ô 3 – Tự viết ghép một-một theo khoảng cách

Sau Ô 2 hoặc chạy riêng với thư viện ở Ô 1. Mỗi lần update nhận chỉ số frame tăng dần và danh sách tâm. Chỉ trả các track có phát hiện ở frame đó.

```python
from math import dist

class CentroidTracker:
    def __init__(self, max_distance=15, max_age=3):
        self.max_distance = max_distance
        self.max_age = max_age
        self.live = {}
        self.next_id = 1

    def update(self, frame_index, centers):
        self.live = {
            key: value for key, value in self.live.items()
            if frame_index - value[1] <= self.max_age
        }
        candidates = [
            (dist(old, center), key, j)
            for key, (old, _) in self.live.items()
            for j, center in enumerate(centers)
        ]
        assigned, used_tracks = {}, set()
        for distance, key, j in sorted(candidates):
            if (distance <= self.max_distance
                    and j not in assigned and key not in used_tracks):
                assigned[j] = key
                used_tracks.add(key)
        visible = {}
        for j, center in enumerate(centers):
            if j not in assigned:
                assigned[j] = self.next_id
                self.next_id += 1
            key = assigned[j]
            self.live[key] = (center, frame_index)
            visible[key] = center
        return visible
```

### Ô 4 – Đọc tuần tự và đối chiếu sau che khuất

Sau Ô 1–3. In ID quan sát ở frame 3, 4, 5. Hình cuối mô tả hai track ở frame 5.

```python
def process(path, tracker):
    cap = cv2.VideoCapture(str(path))
    history, preview = [], None
    try:
        if not cap.isOpened():
            raise OSError(f"Không mở được {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracks = tracker.update(len(history), detect_centers(frame))
            history.append(tracks)
            if len(history) == 6:
                preview = frame.copy()
                for key, (x, y) in tracks.items():
                    cv2.circle(preview, (x, y), 3, (0, 255, 0), -1)
                    cv2.putText(preview, str(key), (x+4, y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    finally:
        cap.release()
    return history, preview

history, preview = process(source, CentroidTracker())
assert len(history) == 12
for index in (3, 4, 5):
    print("Frame", index, "ID:", sorted(history[index]))
plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

```text
Frame 3 ID: [1, 2]
Frame 4 ID: [2]
Frame 5 ID: [1, 2]
```

### Ô 5 – Đo tác động của cận khoảng cách

Sau Ô 4. Giảm cận xuống 6 pixel, nhỏ hơn bước nhảy 8 pixel qua đoạn mất một lần nhìn. Chạy tracker mới từ đầu.

```python
tight, _ = process(source, CentroidTracker(max_distance=6))
print("Cận 15:", sorted(history[5]))
print("Cận 6:", sorted(tight[5]))
print("Tổng hộp qua mọi frame:", sum(map(len, history)))
```

```text
Cận 15: [1, 2]
Cận 6: [2, 3]
Tổng hộp qua mọi frame: 23
```

## Phân tích kết quả và lỗi

Vật trái mất ở frame 4. Với cận 15 px, ID 1 quay lại ở frame 5. Với cận 6 px, bước dịch 8 px qua đoạn mất nhìn làm nó nhận ID 3. Video vẫn có 2 vật, trong khi tổng số hộp qua các frame là 23.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Một vật cứ nhận ID mới | Xem khoảng cách, bước lấy frame và thời gian giữ track. |
| Hai vật hoán đổi ID | Xem đoạn giao nhau. Khoảng cách gần có thể mơ hồ; thử tracker dùng chuyển động. |
| boxes.id đôi lúc rỗng | Kiểm tra trước khi chuyển kiểu; ghi nhận đang thiếu quan sát có ID. |
| ID từ clip cũ xuất hiện ở clip mới | Tạo lại đối tượng theo dõi ở biên luồng. |
| Đếm tổng hộp thành tổng vật | Định rõ đang đếm theo frame, đếm ID hay đếm sự kiện qua vạch. |

## Ứng dụng thực tế

- Theo dõi vị trí khay trên băng chuyền.
- Đo thời gian một kiện nằm trong vùng chờ.
- Đếm sản phẩm đi qua đường chuẩn trong clip đóng gói.

## Tóm tắt

1. Detector nhìn từng frame. Tracker liên kết các phát hiện.
2. Ghép một-một cần điều kiện khoảng cách và tuổi track.
3. Điểm thấp vẫn có ích khi nối track trong ByteTrack.
4. ID có phạm vi theo luồng. Đếm qua vạch cần quy tắc riêng.

```text
Frame → detector → hộp / tâm → ghép track → ID
                                  ↑
                    lịch sử vị trí và frame cuối
```

## Trắc nghiệm

### Nhớ và hiểu

1. Track ID mô tả gì? **A.** Mã lớp COCO · **B.** Dấu nhận dạng theo thời gian trong luồng · **C.** IoU · **D.** FPS
2. Detector theo từng frame trả mặc định gì? **A.** Hộp và điểm từng frame · **B.** Danh tính vật thật toàn đời · **C.** Tốc độ băng chuyền · **D.** Mốc crossing luôn
3. Greedy matching trong bài bắt đầu từ cặp nào? **A.** Xa nhất · **B.** Cùng màu nhất · **C.** Gần nhất còn hợp lệ · **D.** ID lớn nhất
4. ByteTrack có thể dùng hộp điểm thấp để làm gì? **A.** Nối lại track phù hợp · **B.** Tăng FPS ghi · **C.** Đổi nhãn gốc · **D.** Tự cho mọi hộp một ID mới

### Vận dụng

5. Khoảng cách (10,20) tới (13,24) là bao nhiêu? **A.** 3 · **B.** 4 · **C.** 5 · **D.** 7
6. Lần cuối frame 5, max_age=3. Tái xuất frame 9 có giữ ứng viên cũ không? **A.** Có vì 9 nhỏ · **B.** Có vì cách 3 · **C.** Không vì cách 4 · **D.** Không vì mọi lần mất đều xóa
7. Vật dịch 4 px/frame, giữ mỗi frame thứ ba. Bước giữa hai lần xử lý khoảng? **A.** 4 px · **B.** 7 px · **C.** 8 px · **D.** 12 px
8. 12 FPS cho ngân sách xấp xỉ bao nhiêu ms/frame? **A.** 12 · **B.** 83 · **C.** 125 · **D.** 1.200

### Phân tích

9. Hai vật đổi ID khi cắt nhau. Nên kết luận gì? **A.** Detector chắc chắn đổi lớp · **B.** Ghép tâm có thể mơ hồ khi hai vật gần · **C.** FPS nguồn tự tăng · **D.** Tổng hộp bằng số vật
10. Chuyển từ clip A sang B, vẫn gọi persist=True trên cùng tracker. Vấn đề gì? **A.** Trạng thái từ A có thể ảnh hưởng B · **B.** IoU của ảnh tự bằng 1 · **C.** FPS luôn gấp đôi · **D.** Không xảy ra gì trong mọi trường hợp

## Bài tập thực hành

### Bài 1 · Kiểm tra hai hộp không dùng chung ID

Sau Ô 3. Cho hai tâm cũ rồi hai tâm mới gần nhau. In track và kiểm tra mỗi ID chỉ xuất hiện một lần.

```python
# TODO: Dùng tracker mới và kiểm tra kết quả có hai ID.
```

### Bài 2 · Dùng ByteTrack trên chuỗi từ ảnh thật

Sau Ô 1. Dùng ảnh bus.jpg rồi tạo sáu frame với ảnh dịch nhẹ, mô phỏng camera đổi vị trí. Chỉ theo lớp bus. Ghi ID mỗi frame và nêu điều chưa kiểm chứng về chuyển động vật thật. [Ảnh mẫu](https://ultralytics.com/images/bus.jpg)

```python
# TODO: Nạp bus, dịch ảnh mỗi lượt và gọi track với persist=True.
```

### Bài 3 · Đổi tuổi track và so sau che khuất

Sau Ô 4. Chạy video với ít nhất hai giá trị max_age. Báo ID trước, trong và sau khi che, rồi mô tả giới hạn của việc giữ track lâu.

```python
# TODO: Khởi tạo tracker mới cho từng giá trị tuổi và chạy process.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Track liên kết theo gì? | Các phát hiện giữa frame. |
| Mất một frame có nhất thiết mất ID? | Có thể nối nếu track còn hiệu lực. |
| Khi nào reset tracker? | Khi đổi luồng. |
| Vì sao kiểm tra boxes.id? | Có frame chưa có ID. |
| FPS nguồn và tốc độ xử lý có vai trò gì? | Nhịp phát và thông lượng thực. |

## Đọc thêm và chuẩn bị bài sau

CV3.6 dùng detector YOLO cùng ByteTrack, rồi biến chuỗi tọa độ thành sự kiện qua vạch.

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — B liên kết quan sát qua frame. A là lớp, C là độ trùng, D là nhịp.
2. **A** — A mô tả quan sát. B, C, D cần xử lý bổ sung.
3. **C** — C theo khoảng cách đã sắp. A đảo thứ tự, B và D không phải tiêu chí.
4. **A** — A là ý tưởng ghép tiếp. B, C không liên quan, D gán quá rộng.
5. **C** — sqrt(9+16)=5. A, B chỉ có một trục, D cộng hai độ lệch.
6. **C** — 9−5=4 vượt cận. A và B tính sai, D bỏ thời gian giữ.
7. **D** — 3×4=12. A dùng bước gốc, B cộng, C chỉ nhân đôi.
8. **B** — 1.000/12 gần 83. A lấy FPS thành thời gian, C ứng với 8 FPS, D sai đơn vị.
9. **B** — B mô tả giới hạn ghép. A, C, D không suy ra.
10. **A** — Track của A có thể còn sống khi đưa B vào. B, C nhầm thước đo, D bỏ qua trạng thái.

### Bài 1 · Kiểm tra hai hộp không dùng chung ID

Mỗi cặp chỉ được chọn khi cả hộp và ID chưa được dùng.

```python
tracker = CentroidTracker(max_distance=10)
tracker.update(0, [(0, 0), (5, 0)])
out = tracker.update(1, [(1, 0), (3, 0)])
assert set(out) == {1, 2}
print(out)
```

### Bài 2 · Dùng ByteTrack trên chuỗi từ ảnh thật

Nguồn là ảnh thật được dịch để kiểm tra API. Theo dõi vật chuyển động thật cần clip riêng.

```python
import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from urllib.request import urlretrieve

torch.set_num_threads(2)
path = Path(ASSETS) / "bus.jpg"
if not path.is_file():
    path = Path("cv3_bus.jpg")
    urlretrieve("https://ultralytics.com/images/bus.jpg", path)
sample = cv2.imread(str(path))
h, w = sample.shape[:2]
net = YOLO("yolo11n.pt")
bus_id = next(i for i, name in net.names.items() if name == "bus")
for i in range(6):
    transform = np.float32([[1, 0, 3*i], [0, 1, 0]])
    moved = cv2.warpAffine(sample, transform, (w, h))
    result = net.track(moved, persist=True, tracker="bytetrack.yaml",
                       conf=0.10, imgsz=416, classes=[bus_id],
                       device="cpu", verbose=False)[0]
    ids = result.boxes.id
    print(i, [] if ids is None else ids.int().tolist())
```

### Bài 3 · Đổi tuổi track và so sau che khuất

Với max_age=1, sau frame mất, khoảng cách thời gian từ 3 đến 5 là 2 nên ID cũ bị xóa.

```python
for age in (1, 3):
    trial, _ = process(source, CentroidTracker(max_age=age))
    ids = [sorted(trial[i]) for i in (3, 4, 5)]
    print(age, ids)
```
