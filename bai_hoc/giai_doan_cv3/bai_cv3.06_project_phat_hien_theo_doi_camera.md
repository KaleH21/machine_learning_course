# Bài CV3.6 – Project CV-3: Phát hiện và theo dõi vật qua camera

> **CV3 · 3 buổi** · Ghép detector tùy chỉnh, ByteTrack, đếm qua vạch và đánh giá kết quả.

## Sau bài này bạn có thể

- Nạp mô hình detector từ CV3.4 và theo dõi các phát hiện theo từng frame.
- Viết quy tắc đếm theo hướng, dùng vùng đệm và thời hạn nối sự kiện.
- Đo sai số đếm, thông lượng và tìm lỗi trong khung hình.
- Dùng cùng hàm cho file video hoặc camera cục bộ, kiểm tra tệp xuất bằng cách mở lại.

## Ôn nhanh

CV3.1 dùng tọa độ hộp, CV3.2 chấm detector, CV3.4 tạo weights riêng, CV3.5 giữ ID. CV1.6 đọc nguồn và ghi tệp video.

## Đề bài và trực giác

Trên bàn phân loại, chỉ đếm nắp xanh đi từ trên xuống dưới một vạch ngang. Một nắp đứng trên vạch vài frame chỉ nên được tính một lần. Nắp đi ngược chiều không được tính. Đầu vào là hình từ clip hoặc camera cố định, đầu ra là video có hộp, ID, vạch, tổng đếm và danh sách frame xảy ra sự kiện.

Hãy hình dung hai bên vạch có hai vùng quan sát rõ ràng. Nếu một vật vừa chạm vạch và lùi lại, nó chưa qua. Đợi đến khi thấy cùng ID ở vùng bên kia. Dùng đoạn video có số thật xác định trước để tìm lỗi theo từng công đoạn.

## Thiết kế và cách đánh giá

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Counting line | Vạch đếm | Vạch ngang tại 50% chiều cao khung hình. |
| Hysteresis band | Vùng đệm chống dao động | Bỏ thay đổi bên trong dải ±3 pixel quanh vạch. |
| Crossing event | Sự kiện qua vạch | Cùng ID chuyển từ phía trên rõ ràng sang phía dưới rõ ràng. |
| Event count error | Sai số đếm sự kiện | Thật có 2 lượt, dự đoán 1 thì lỗi tuyệt đối là 1. |
| Throughput | Thông lượng | Số frame đọc, xử lý và ghi chia thời gian thực. |

### Đếm theo hướng

Gọi `L` là tọa độ y của vạch, `m` là nửa bề rộng vùng đệm, `y` là tâm hộp, tất cả theo pixel. Phía trên nếu `y < L−m`. Phía dưới nếu `y > L+m`. Phần còn lại dùng để giữ bên đã biết. Ví dụ `L=64`, `m=3`, chuỗi y là 58, 63, 65, 70. Chỉ ở 70 mới xác nhận đã đi từ trên xuống. Lần đầu thấy một ID dưới vạch chưa cho bằng chứng đã đi qua. Mỗi ID chỉ đếm một lần trong clip. Một quy tắc khác có thể đếm nhiều lượt cho cùng ID nếu nghiệp vụ cần.

Nếu lần cuối thấy ID ở frame `i` và lần này ở frame `j`, độ hở là `j−i` frame, tính theo chỉ số khung của nguồn đã đọc. Ví dụ 6 đến 11 lệch 5 frame. Nếu lớn hơn giới hạn 6, đặt lại bên trước đó, vì chưa biết vật đi đâu trong khoảng mất quan sát. Giá trị này là tham số nghiệp vụ của bộ đếm, độc lập tuổi track của ByteTrack. Khi ID bị đổi ở ngay vạch, sự kiện có thể bị bỏ sót. Khi ID bám nhầm sang vật khác, có thể sinh lượt ảo.

### Chấm từng nhóm lỗi

Chốt một cấu hình trên clip hiệu chỉnh, sau đó chạy clip đánh giá. Trước khi đổi tracker, kiểm tra detector riêng ở một vài frame. Với weights mẫu, ở clip hiệu chỉnh hộp đúng chỉ có điểm khoảng 0,046–0,056. Cấu hình confidence 0,15 cắt mất các hộp trước lúc ghép. Ngưỡng cấp ID mặc định của ByteTrack cũng cao hơn dải điểm này. Bài dùng cấu hình tracker riêng cho weights mẫu. `fuse_score=False` dùng chi phí vị trí khi ghép thay vì làm điểm thấp giảm chất lượng ghép thêm lần nữa. Chạy lại hiệu chỉnh khi đổi weights hoặc camera. Với sai số tuyệt đối `e=|d−g|`, `d` là số lượt dự đoán và `g` là số lượt thật. Đơn vị là lượt/clip. Ví dụ hai clip có số thật 2 và 1, dự đoán 2 và 0. MAE là `(0+1)/2=0,5` lượt/clip. Tổng đúng vẫn có thể che lỗi bù nhau, vì vậy lưu frame mỗi lần tăng đếm và xem đoạn trước/sau vạch. Một chỉ số như IDF1 cần nhãn ID chuẩn theo thời gian và giao thức riêng. Bài này chưa dùng số ID riêng lẻ để thay IDF1.

## Phần 1 – Chuẩn bị đầu vào và quy tắc đếm

Thực hiện một phần mỗi buổi. Dùng cv3_caps_best.pt do CV3.4 tạo. Nếu mở notebook mới, tải tệp đó vào thư mục làm việc của phiên. Giữ nguyên weights, ảnh đầu vào mục tiêu 128 và lớp 0 khi chạy ví dụ mô phỏng.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "ultralytics==8.3.203" "lap>=0.5.12" matplotlib
```

### Ô 1 – Nạp thư viện, đặt đường dẫn và cấu hình

Ô đầu tiên. Chạy CV3.4 trước. Bắt đầu với confidence 0,018, vạch nửa chiều cao và vùng đệm tương đối theo chiều cao. Cấu hình tracker đặt riêng theo điểm đã quan sát trên clip hiệu chỉnh. CPU chạy được.

```python
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from ultralytics import YOLO

torch.set_num_threads(2)
checkpoint = Path("cv3_caps_best.pt")
if not checkpoint.is_file():
    raise FileNotFoundError("Cần cv3_caps_best.pt từ bài CV3.4.")
folder = Path("cv3_camera_demo")
folder.mkdir(exist_ok=True)
codec = cv2.VideoWriter_fourcc(*"MJPG")
settings = {"conf": 0.018, "imgsz": 128, "device": "cpu"}
tracker_path = folder / "bytetrack_caps.yaml"
tracker_cfg = {
    "tracker_type": "bytetrack", "track_high_thresh": 0.025,
    "track_low_thresh": 0.018, "new_track_thresh": 0.030,
    "track_buffer": 15, "match_thresh": 0.8, "fuse_score": False
}
tracker_path.write_text(yaml.safe_dump(tracker_cfg), encoding="utf-8")
print("Đã tìm thấy:", checkpoint.name)
```

### Ô 2 – Tạo clip hiệu chỉnh và hai clip đánh giá

Sau Ô 1. Dữ liệu tự tạo khác các ảnh đã học. Clip hiệu chỉnh có một nắp đi xuống. Hai clip đánh giá lần lượt có hai nắp đi xuống và một nắp mỗi hướng.

```python
def synthetic_video(path, motions, background=38):
    writer = cv2.VideoWriter(str(path), codec, 12.0, (128, 128))
    try:
        if not writer.isOpened():
            raise OSError("Không ghi được MJPG/AVI.")
        for i in range(24):
            frame = np.full((128, 128, 3), background, dtype=np.uint8)
            for x, start_y, step_y, radius in motions:
                y = start_y + step_y*i
                cv2.circle(frame, (x, y), radius, (230, 115, 25), -1)
                cv2.circle(frame, (x, y), radius-3, (200, 100, 20), 1)
            writer.write(frame)
    finally:
        writer.release()

cal = folder / "cal.avi"
down = folder / "down.avi"
mixed = folder / "mixed.avi"
synthetic_video(cal, [(37, 27, 3, 15)])
synthetic_video(down, [(34, 29, 3, 14), (91, 24, 3, 16)], background=42)
synthetic_video(mixed, [(39, 25, 3, 16), (93, 100, -3, 15)], background=47)
expected = {down: 2, mixed: 1}
print("Số lượt thật trong hai clip đánh giá:", list(expected.values()))
```

```text
Số lượt thật trong hai clip đánh giá: [2, 1]
```

### Ô 3 – Viết và thử quy tắc qua vạch

Sau Ô 1. Dữ liệu vị trí tự tạo kiểm tra dao động vùng đệm và lần qua lặp. Trigger chỉ bật cho lần đi xuống đầu tiên của ID.

```python
class LineCounter:
    def __init__(self, line_y, margin=3, max_gap=6):
        self.line_y = line_y
        self.margin = margin
        self.max_gap = max_gap
        self.state = {}
        self.counted = set()
        self.events = []

    def update(self, frame_index, key, y):
        previous, last = self.state.get(key, (0, frame_index))
        if frame_index-last > self.max_gap:
            previous = 0
        side = 0
        if y < self.line_y-self.margin:
            side = -1
        elif y > self.line_y+self.margin:
            side = 1
        self.state[key] = (side or previous, frame_index)
        if previous == -1 and side == 1 and key not in self.counted:
            self.counted.add(key)
            self.events.append((frame_index, key))

counter = LineCounter(64)
for i, y in enumerate([58, 63, 65, 70, 60, 58, 72]):
    counter.update(i, 5, y)
assert counter.events == [(3, 5)]
print("Sự kiện tính tay:", counter.events)
```

```text
Sự kiện tính tay: [(3, 5)]
```

## Phần 2 – Nối detector, tracker và video

### Ô 4 – Xử lý file hoặc camera theo thứ tự

Sau Ô 1 và Ô 3. Mỗi lần gọi tạo tracker mới. Ghi AVI ở FPS nguồn; nếu camera không báo FPS, dùng camera_fps để ghi. max_frames cần tăng nếu clip dài hơn.

```python
def run_stream(source, output, max_frames=300, camera_fps=12.0):
    is_camera = isinstance(source, int)
    if not is_camera and Path(source).resolve() == Path(output).resolve():
        raise ValueError("Chọn tệp xuất khác tệp nguồn.")
    net = YOLO(str(checkpoint))
    cap = cv2.VideoCapture(source if is_camera else str(source))
    writer, counter, preview = None, None, None
    count = 0
    try:
        if not cap.isOpened():
            raise OSError(f"Không mở được nguồn {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            if not is_camera:
                raise ValueError("Tệp nguồn không có FPS hợp lệ.")
            fps = camera_fps
        begin = perf_counter()
        for i in range(max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                counter = LineCounter(h//2, margin=max(2, round(h*0.025)))
                writer = cv2.VideoWriter(str(output), codec, fps, (w, h))
                if not writer.isOpened():
                    raise OSError(f"Không ghi được {output}")
            result = net.track(
                frame, persist=True, tracker=str(tracker_path),
                classes=[0], verbose=False, **settings
            )[0]
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for key, box in zip(boxes.id.int().tolist(),
                                    boxes.xyxy.tolist()):
                    counter.update(i, key, (box[1]+box[3])/2)
            preview = result.plot()
            row = counter.line_y
            cv2.line(preview, (0, row), (w-1, row), (0, 230, 230), 1)
            cv2.putText(preview, f"Count: {len(counter.events)}", (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            writer.write(preview)
            count += 1
        if not count:
            raise OSError("Nguồn mở nhưng chưa đọc được frame nào.")
        elapsed = perf_counter()-begin
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return counter.events, count, count/elapsed, preview
```

## Phần 3 – Đánh giá và thử camera

### Ô 5 – Chạy clip hiệu chỉnh

Sau Ô 2 và Ô 4. Clip này có một lượt đi xuống. Xem khung và tổng đếm. Nếu chưa thấy ID, xem điểm của hộp ở frame đầu, so với ngưỡng trong cả settings và YAML rồi chốt trước Ô 6.

```python
probe = cv2.VideoCapture(str(cal))
try:
    ok, first_frame = probe.read()
    if not ok:
        raise OSError("Không đọc được clip hiệu chỉnh.")
finally:
    probe.release()
raw_detector = YOLO(str(checkpoint))
detection = raw_detector.predict(first_frame, imgsz=128, conf=0.001,
                                 device="cpu", verbose=False)[0]
scores = sorted(detection.boxes.conf.tolist(), reverse=True)
print("Ba điểm cao nhất:", [round(score, 3) for score in scores[:3]])

cal_events, _, _, cal_preview = run_stream(cal, folder / "cal_out.avi")
print("Hiệu chỉnh, số lượt:", len(cal_events))
plt.imshow(cv2.cvtColor(cal_preview, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

```text
Ba điểm cao nhất: [0.048, 0.018, 0.014]
Hiệu chỉnh, số lượt: 1
```

### Ô 6 – Đánh giá hai clip với cấu hình vừa chốt

Sau Ô 5. Giữ nguyên cấu hình đã chọn. In tổng số frame, các mốc qua vạch, MAE và thông lượng tính cả đọc, suy luận và ghi. Thông lượng phụ thuộc máy.

```python
errors = []
for source, label in expected.items():
    output = folder / (source.stem + "_out.avi")
    events, frame_count, throughput, preview = run_stream(source, output)
    errors.append(abs(len(events)-label))
    print(f"{source.stem}: {len(events)}/{label}, {frame_count} frame, "
          f"{throughput:.1f} frame/giây")
    print("Frame sự kiện:", [frame for frame, _ in events])
print(f"MAE: {np.mean(errors):.2f} lượt/clip")
```

```text
down: 2/2, 24 frame, <tùy máy> frame/giây
Frame sự kiện: [13, 15]
mixed: 1/1, 24 frame, <tùy máy> frame/giây
Frame sự kiện: [14]
MAE: 0.00 lượt/clip
```

### Ô 7 – Mở video xuất để xác minh

Sau Ô 6. Chọn tệp down_out.avi. Đếm frame đọc lại và xem ảnh có vạch cũng như tổng, ở frame cuối của clip.

```python
def readable_frames(path):
    cap = cv2.VideoCapture(str(path))
    total = 0
    last = None
    try:
        if not cap.isOpened():
            raise OSError(f"Không đọc được {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            last = frame
            total += 1
    finally:
        cap.release()
    return total, last

frames, last = readable_frames(folder / "down_out.avi")
assert frames == 24
print("Số frame mở lại:", frames)
plt.imshow(cv2.cvtColor(last, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

```text
Số frame mở lại: 24
```

### Thử với camera cục bộ

Chạy sau khi đã định nghĩa run_stream trong Python trên máy có camera, giữ checkpoint ở thư mục làm việc. Quay bàn trống và vài nắp đi xuống, đi lên, hoặc dừng sát vạch. Tệp kết quả nhận tối đa 120 frame. Đo số thật từ cảnh trước khi xem tổng chương trình. Nếu học trên Colab, quay bằng máy của bạn, tải clip lên rồi gọi run_stream với đường dẫn tệp.

```python
# Chỉ gọi số thiết bị camera trên máy đã gắn camera.
events, count, speed, preview = run_stream(
    0, folder / "webcam_out.avi", max_frames=120
)
print("Lượt:", len(events), "frame:", count, "FPS xử lý:", round(speed, 1))
```

## Phân tích kết quả, lỗi và báo cáo

Ở lần chạy mẫu, mẫu hiệu chỉnh có 1 lượt. Hai clip đánh giá có lần lượt 2 và 1 lượt đi xuống, cho MAE 0,00 lượt/clip. Xem các frame ghi sự kiện để kiểm tra vật đi ngược trong clip mixed đã được bỏ qua. Hai clip này chỉ đo hoạt động dưới điều kiện mô phỏng. Khi dùng camera thật, báo lại các số và trường hợp mất ID riêng.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Nắp thật chưa có hộp | Mở ảnh từng frame, kiểm tra tập train và confidence. |
| Có hộp trước và sau nhưng không đếm | So ID quanh vạch, thời hạn nối và phía ổn định trước đó. |
| Vật đứng sát vạch bị tính lặp | Xem đã giữ trạng thái vùng đệm và một lần mỗi ID hay chưa. |
| Nhầm lượt sau khi đổi nguồn | Dùng phiên tracker mới, lưu sự kiện theo từng clip. |
| Số đúng nhưng thời điểm nhầm | Đối chiếu từng frame crossing với clip chuẩn để phát hiện lỗi bù nhau. |

Nộp notebook, weights hoặc nguồn tạo weights, quy ước khác biệt giữa clip hiệu chỉnh và clip đánh giá, video có vạch, bảng số lượt thật và dự đoán, MAE và một đoạn phân tích lỗi. Với video thật, ghi vị trí camera, hướng vạch, độ phân giải, ánh sáng và cách chọn frame. Đo cả điều kiện có vật, ảnh trống và trường hợp hai vật đứng gần nhau.

## Ứng dụng thực tế

- Đếm kiện qua vùng xuất hàng theo một hướng.
- Ghi số lần khay di chuyển qua một vị trí trên dây chuyền.
- Theo dõi vật thể trong video thí nghiệm để phát hiện thời điểm vượt ranh giới.

## Tóm tắt

1. Detector tạo hộp, tracker nối ID, bộ đếm ghi sự kiện.
2. Dải đệm giúp chống dao động quanh vạch.
3. Clip hiệu chỉnh và đánh giá có vai trò riêng.
4. Xem frame sự kiện ngoài việc kiểm tra tổng số.
5. Giải phóng nguồn ghi rồi mở lại để xác nhận tệp.

```text
Frame → YOLO → ByteTrack → tâm / ID → quy tắc qua vạch
                                      ↓
                           video + danh sách sự kiện + MAE
```

## Trắc nghiệm

### Nhớ và hiểu

1. Đầu ra chính của đồ án là gì? **A.** Nhãn toàn ảnh · **B.** Hộp, ID và lượt qua vạch · **C.** Histogram · **D.** Mặt nạ từng pixel
2. Vùng đệm quanh vạch xử lý gì? **A.** Dao động nhỏ của tâm · **B.** Thêm lớp COCO · **C.** Tăng FPS · **D.** Đổi codec
3. Dữ liệu nào cần chốt trước khi xem kết quả? **A.** Số thật và điều kiện đánh giá · **B.** Màu tiêu đề notebook · **C.** Tên optimizer ngẫu nhiên · **D.** FPS xử lý cuối
4. Tại sao dùng tracker mới mỗi clip? **A.** ID và trạng thái thuộc từng nguồn · **B.** IoU không còn tồn tại · **C.** Ảnh tự đổi màu · **D.** Tăng bộ nhớ

### Vận dụng

5. Vạch y=64, đệm 3. Chuỗi y=58,63,70. Khi nào có sự kiện? **A.** 58 · **B.** 63 · **C.** 70 · **D.** Cả ba
6. Một vật xuất hiện lần đầu dưới vạch. Đếm ngay không? **A.** Có luôn · **B.** Chỉ khi score cao · **C.** Không, cần thấy cùng ID ở phía trên trước · **D.** Đếm hai lần
7. Số thật [2,1], số đo [2,0]. MAE bằng bao nhiêu? **A.** 0 · **B.** 0,5 · **C.** 1 · **D.** 1,5
8. Nguồn 12 FPS, xử lý 24 frame trong 3 giây. Thông lượng bằng gì? **A.** 3 · **B.** 8 · **C.** 12 · **D.** 24

### Phân tích

9. Có hộp trên cả hai phía nhưng ID khác. Điều nào có thể xảy ra? **A.** Bộ đếm bỏ lượt vì thiếu lịch sử cùng ID · **B.** Luôn đếm đúng · **C.** IoU bằng 1 · **D.** Nhịp nguồn tự giảm
10. Mô hình chấm tổng đúng nhưng hai frame sự kiện sai. Làm gì? **A.** Chỉ báo tổng · **B.** So từng sự kiện độc lập để phát hiện lỗi bù · **C.** Đặt FPS bằng tổng · **D.** Tắt log

## Bài tập thực hành

### Bài 1 · Thử khoảng mất quan sát

Sau Ô 3. Đặt tâm trên tại frame 0 rồi ở dưới tại frame 8, max_gap=6. Kiểm tra lượt đếm.

```python
# TODO: Tạo LineCounter mới và xác nhận không có sự kiện.
```

### Bài 2 · Đếm trên video quay thật

Sau Ô 4. Quay một clip ngắn có nắp theo hai hướng, ghi số thật trước khi chạy. Lấy video từ phiên khác với ảnh gán nhãn. Thay đường dẫn trong lời giải. Nếu dùng nền và vật khác, có thể cần checkpoint huấn luyện trên chính bộ ảnh đó.

```python
# TODO: Chọn video của bạn, đặt số thật và xem lại các frame sự kiện.
```

### Bài 3 · Kiểm tra di chuyển ngược và lặp

Sau Ô 3. Tạo ba chuỗi độc lập cho vật đi lên, dao động quanh vạch, và đi xuống hai lần cùng ID. Tiêu chí đạt gồm đúng hướng, đúng trạng thái và số lượt mong đợi.

```python
# TODO: Tạo chuỗi và kiểm tra với bộ đếm mới mỗi lần.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Đếm khi nào? | Cùng ID chuyển rõ từ trên xuống dưới. |
| Vùng đệm dùng làm gì? | Giữ bên cũ khi tâm dao động gần vạch. |
| Cần giữ frame sự kiện vì sao? | Để xác định từng lần đếm đúng hay sai. |
| Camera trên Colab dùng thế nào? | Quay clip cục bộ rồi tải file lên. |
| Khi đổi nguồn nên làm gì với tracker? | Khởi tạo lại. |

## Đọc thêm và chuẩn bị bài sau

CV4 mở rộng sang đầu ra theo pixel và đọc chữ. Nếu cần đo phần diện tích của nắp bị che, hộp detection có đủ để trả lời không?

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — B đúng với hệ thống phát hiện và theo dõi. A thiếu vị trí, C và D là biểu diễn khác.
2. **A** — Vùng đệm giữ bên ổn định. B, C, D không liên quan.
3. **A** — A dùng để báo chất lượng độc lập. B và C không quyết định sự kiện, D là phép đo sau.
4. **A** — A tránh mang track sang nguồn mới. B, C và D không phải lý do.
5. **C** — 58 ở trên, 63 vùng đệm, 70 dưới. A khởi tạo, B chưa sang bên, D đếm lặp.
6. **C** — Chưa có bằng chứng qua vạch. A, B và D bỏ điều kiện lịch sử.
7. **B** — Sai số 0 và 1 lấy trung bình 0,5. A bỏ lỗi, C lấy tổng, D nhầm số thật.
8. **B** — 24/3=8 frame mỗi giây. A là thời gian, C là nhịp nguồn, D là tổng frame.
9. **A** — Quy tắc gắn với ID. B bỏ điều kiện, C và D không suy ra.
10. **B** — B giữ thông tin vị trí thời gian. A có thể che lỗi, C và D không chẩn đoán được.

### Bài 1 · Thử khoảng mất quan sát

Qua giới hạn frame, bên trước bị đặt lại.

```python
check = LineCounter(64, max_gap=6)
check.update(0, 7, 55)
check.update(8, 7, 75)
assert not check.events
print("Không nối qua khoảng mất dài.")
```

### Bài 2 · Đếm trên video quay thật

Đoạn dưới chạy thử bằng clip mixed. Đổi nguồn và nhãn theo clip bạn tự quay để kiểm tra camera thật.

```python
source = mixed  # Ví dụ thay bằng Path("nap_phien_moi.mp4").
actual_count = 1  # Đổi theo lượt thực đã ghi trước.
events, _, _, _ = run_stream(source, folder / "review_out.avi")
error = abs(len(events)-actual_count)
print("Sai số:", error, "frame sự kiện:", [f for f, _ in events])
```

### Bài 3 · Kiểm tra di chuyển ngược và lặp

Một ID được đếm tối đa một lần. Hai chuỗi đầu không tạo chuyển từ trên rõ ràng sang dưới rõ ràng.

```python
sequences = [[75, 68, 62, 55], [63, 66, 62, 65],
             [55, 75, 54, 76]]
for ys, wanted in zip(sequences, (0, 0, 1)):
    check = LineCounter(64)
    for i, y in enumerate(ys):
        check.update(i, 9, y)
    assert len(check.events) == wanted
print("Đạt ba ca quy tắc.")
```
