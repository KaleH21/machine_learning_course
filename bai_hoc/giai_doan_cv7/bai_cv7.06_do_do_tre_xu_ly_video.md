# Bài CV7.6 – Đo độ trễ và xử lý video thực tế

> **CV7 · 2 buổi** · Buổi 1 đo p50, p95 và ảnh hưởng của hàng đợi. Buổi 2 benchmark video thật trên CPU.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tính độ trễ theo phân vị và phân biệt với thông lượng.
- So FIFO và giữ frame mới nhất khi xử lý chậm hơn nguồn.
- Đo thời gian theo bước, RSS và tỷ lệ rơi frame đúng mẫu số.

## Ôn nhanh kiến thức cần có

CV1.6 đọc video và FPS, CV6.5 lấy mẫu theo thời gian, CV7.5 chốt runtime. Bài nối các nội dung vận hành ở phần C.

## Mở đầu

Camera gửi 25 frame mỗi giây. Bộ xử lý chỉ làm xong một frame sau 55 ms. Dùng hàng đợi dài giúp giữ mọi frame, nhưng màn hình có thể hiện cảnh đã cũ. Dây chuyền kiểm đếm lại cần biết đã mất bao nhiêu khung.

## Trực giác

Một quầy phục vụ chậm hơn khách đến sẽ tạo hàng chờ. Nếu ưu tiên thấy trạng thái mới nhất, có thể bỏ yêu cầu cũ. Bạn phải công bố chính sách đó, vì số yêu cầu xử lý được và trải nghiệm người dùng sẽ đổi.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| End-to-end latency | Độ trễ đầu cuối | Từ lúc frame có mặt tại đầu vào đến lúc có kết quả. | 20 ms chờ cộng 55 ms xử lý. |
| Percentile | Phân vị | Mốc cho biết phần lớn mẫu nằm đến đâu. | p95 của danh sách 20 mẫu theo nearest rank là mẫu 19. |
| Throughput | Thông lượng | Số phần tử xử lý trong một giây. | 18 frame/s. |
| Dropped frame | Frame bị bỏ | Frame nguồn không có kết quả theo chính sách. | Giữ frame mới và bỏ frame đang chờ cũ. |
| Resident Set Size | Bộ nhớ thường trú | Lượng RAM đang gắn với tiến trình. | RSS đọc bằng psutil trong quá trình chạy. |

### Công thức và mốc thời gian

Với frame i, $L_i=t_{\text{xong},i}-t_{\text{đến},i}$ tính theo ms. Ví dụ đến ở 40 ms và xong 110 ms thì trễ 70 ms. Với n mẫu sắp tăng và phân vị p trong (0,1], nearest rank lấy vị trí $\lceil pn\rceil$ tính từ 1. Danh sách [10,20,30,90] ms có p50=20 ms và p95=90 ms theo quy tắc này. Thông lượng lấy số frame hoàn thành chia số giây quan sát. Nếu 45/50 frame có kết quả, tỷ lệ rơi là (50−45)/50=10%. Ghi rõ mẫu số là frame quan sát ở đầu vào. Nếu decoder có lỗi trước điểm đo, ghi lỗi decode riêng.

Warmup trước khi tính số, ghi thiết bị, provider, dtype, độ phân giải và chính sách đệm. Tách thời gian decode, tiền xử lý, suy luận và hậu xử lý hoặc gửi kết quả khi có. Đo GPU cần đồng bộ theo backend trước lúc chốt thời gian. RSS lấy nhiều mốc trong workload để có giá trị lớn nhất đã quan sát, còn peak thật có thể cao hơn giữa các lần đọc. [ONNX Runtime performance](https://onnxruntime.ai/docs/performance/) · [psutil Process.memory_info](https://psutil.readthedocs.io/en/latest/#psutil.Process.memory_info)

Ở xử lý online, FIFO ưu tiên giữ thứ tự, nhưng có thể tồn đọng. Hàng đợi một phần tử kiểu latest-only ưu tiên kết quả cập nhật, có thể bỏ frame ngắn quan trọng. Lựa chọn gắn với tác vụ như đếm vật đi qua vạch hay hiển thị trực tiếp.

## Thực hành Colab

### Ô 1 – Mô phỏng hàng đợi theo mốc ms

Python chuẩn. Mười frame tới cách nhau 40 ms và thời gian xử lý cố định 55 ms. Giả sử không ngắt một frame đang chạy.

```python
from collections import deque
from math import ceil


def percentile(values, p):
    ordered = sorted(values)
    return ordered[ceil(p * len(ordered)) - 1]


def simulate(arrivals, duration, keep_latest):
    waiting = deque()
    now, index, dropped = 0, 0, 0
    latency = []
    while index < len(arrivals) or waiting:
        if not waiting:
            now = max(now, arrivals[index])
        while index < len(arrivals) and arrivals[index] <= now:
            if keep_latest and waiting:
                waiting.popleft()
                dropped += 1
            waiting.append(arrivals[index])
            index += 1
        start = waiting.popleft()
        now += duration
        latency.append(now - start)
    return latency, dropped


arrivals = list(range(0, 400, 40))
for policy in (False, True):
    lat, dropped = simulate(arrivals, 55, policy)
    print(policy, len(lat), dropped, percentile(lat, 0.50),
          percentile(lat, 0.95))
```

```text
False 10 0 115 190
True 8 2 70 90
```

Thứ tự cột là latest-only, số kết quả, số frame rơi, p50 và p95 tính theo ms. FIFO giữ cả 10 frame nhưng p95 là 190 ms. Latest-only giảm p95 xuống 90 ms và bỏ 2/10 frame.

### Ô 2 – Cài gói đọc RSS

Nếu OpenCV chưa có, cài opencv-python-headless trong một ô riêng. Colab thường có OpenCV. Ở đây chỉ cài psutil.

```python
%pip install -q psutil
```

### Ô 3 – Đo video thật phát từ tệp

Sau ô 1–2. Tải đoạn Megamind mẫu của OpenCV nếu chưa có. Canny là workload minh họa. Tính p50/p95 của decode + xử lý, đo RSS ngay sau mỗi frame. Tệp được đọc nhanh hết mức, không phát theo FPS nguồn. [Video mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/Megamind.avi)

```python
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import cv2 as cv
import psutil

path = Path("Megamind.avi")
if not path.is_file():
    base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
    urlretrieve(base + path.name, path)
cv.setNumThreads(1)
process = psutil.Process()


def work(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return cv.Canny(gray, 70, 150)


cap = cv.VideoCapture(str(path))
if not cap.isOpened():
    raise ValueError("Không mở được video")
try:
    for _ in range(10):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Không đủ frame warmup")
        work(frame)
    rss_start = process.memory_info().rss
    rss_peak = rss_start
    decode, processing, end_to_end = [], [], []
    benchmark_start = perf_counter()
    for _ in range(120):
        t0 = perf_counter()
        ok, frame = cap.read()
        t1 = perf_counter()
        if not ok:
            break
        work(frame)
        t2 = perf_counter()
        decode.append(1000 * (t1 - t0))
        processing.append(1000 * (t2 - t1))
        end_to_end.append(1000 * (t2 - t0))
        rss_peak = max(rss_peak, process.memory_info().rss)
    elapsed = perf_counter() - benchmark_start
finally:
    cap.release()

if not end_to_end:
    raise ValueError("Thiếu frame đo")
print("frames", len(end_to_end), "FPS xử lý", round(len(end_to_end)/elapsed, 1))
for name, values in (("decode", decode), ("Canny", processing),
                     ("đầu cuối từ tệp", end_to_end)):
    print(name, [round(percentile(values, p), 2) for p in (0.50, 0.95)])
print("RSS đầu/đỉnh đã đọc (MiB)", [round(x / 2**20, 1)
                                     for x in (rss_start, rss_peak)])
```

```text
frames 120 FPS xử lý 596.9
decode [0.71, 1.09]
Canny [0.84, 1.15]
đầu cuối từ tệp [1.57, 2.1]
RSS đầu/đỉnh đã đọc (MiB) [209.7, 209.8]
```

Một lần chạy CPU Windows với OpenCV 4.12, một luồng xử lý OpenCV và video 720 × 528. Độ trễ theo ms, mỗi cặp là p50/p95. Thông lượng và RSS thay đổi theo máy, codec và tải nền.

## Lỗi thường gặp

- Đồng nhất độ trễ với nghịch đảo FPS. Hàng đợi có thể tăng độ trễ dù thông lượng ổn định.
- Chỉ ghi trung bình và bỏ p95. Đọc thời gian dài ở đuôi và số frame đã đo.
- Gọi benchmark đọc tệp là độ trễ camera trực tiếp. Muốn đo live cần timestamp và thống kê khung nguồn.

## Ứng dụng thực tế

- Theo dõi độ trễ overlay trên màn hình giám sát.
- Đánh giá bộ xử lý video ở thiết bị giới hạn bộ nhớ.

## Tóm tắt

- Độ trễ, thông lượng, drop và RSS là các đại lượng riêng.
- Ghi chính sách đệm và mốc thời gian.
- Tái đo trên thiết bị đích theo khối lượng việc thật.

```text
Frame đến → đợi hoặc bị bỏ → decode → xử lý → kết quả → p50, p95, FPS, drop
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Độ trễ đầu cuối bắt đầu từ đâu?

- A. Mốc tới đầu vào đã định
- B. Lúc cuối xử lý
- C. Tên video
- D. FPS nguồn

**Câu 2.** Thông lượng tính gì?

- A. Pixel trên ảnh
- B. Frame hoàn thành mỗi giây
- C. Số người
- D. Xác suất lớp

**Câu 3.** Latest-only ưu tiên gì?

- A. Giữ tất cả frame
- B. Bitrate cao
- C. Frame đang chờ mới nhất
- D. Nhiều nhãn

**Câu 4.** RSS đo gì?

- A. Thời gian decode
- B. Số frame
- C. Kích thước mô hình disk
- D. Bộ nhớ thường trú của tiến trình

### Vận dụng

**Câu 5.** Frame đến 40 ms, xong 110 ms. Trễ?

- A. 70 ms
- B. 40 ms
- C. 110 ms
- D. 150 ms

**Câu 6.** 45 trên 50 frame hoàn thành. Drop?

- A. 90%
- B. 10%
- C. 45%
- D. 5%

**Câu 7.** 20 mẫu sắp tăng, p95 nearest rank dùng vị trí nào?

- A. 1
- B. 20
- C. 19
- D. 18

**Câu 8.** 30 frame hoàn thành trong 2 giây. Thông lượng?

- A. 30
- B. 60
- C. 2
- D. 15 frame/s

### Phân tích

**Câu 9.** FIFO chậm hơn nguồn có thể gây gì?

- A. Frame vẫn ra nhưng ngày càng cũ
- B. Tự giảm độ trễ
- C. Không có bộ nhớ dùng
- D. Luôn tăng FPS tới nguồn

**Câu 10.** CPU đọc tệp nhanh hơn nguồn live. Điều nào kết luận được?

- A. Sẽ đạt mọi yêu cầu live
- B. Tốc độ offline trên cấu hình đo
- C. Không có drop ở camera
- D. Không cần đo hàng đợi

## Bài tập thực hành

### Bài 1 – Cơ bản

Dùng thời gian xử lý 20 ms, nguồn 40 ms. So hai chính sách với cùng arrivals.

```python
duration = 20
# TODO: chạy mô phỏng hai chính sách
```

### Bài 2 – Trung bình

Dùng clip thật của ô 3 và so Canny ở hai độ phân giải. Ghi số frame, decode p95 và xử lý p95. [Video mẫu OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/Megamind.avi)

```python
resolutions = [(720, 528), (360, 264)]
# TODO: chạy lại vòng benchmark với cùng đoạn
```

### Bài 3 – Thử thách

Đo hoặc mô phỏng nguồn live có nhịp không đều. Tiêu chí gồm p95, FPS, dropped và cách kiểm tra một sự kiện ngắn có nằm trong frame bị bỏ.

```python
policy_results = []
# TODO: chốt nhịp nguồn và log từng frame
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| p95 dùng để đọc gì? | Đuôi độ trễ. |
| Drop có mẫu số nào? | Số frame đến ở điểm quan sát. |
| RSS khác kích thước model ở đâu? | RSS là bộ nhớ trong tiến trình. |
| Warmup để làm gì? | Loại thời gian khởi tạo khỏi đo ổn định. |
| Đọc tệp nhanh khác live ở đâu? | Tệp không giữ nhịp nguồn và không đo hàng đợi live. |

## Đọc thêm và câu hỏi chuyển bài

Khi đã có số đo ban đầu, cần ghi gì để phát hiện hệ thống xuống chất lượng sau triển khai? [Theo dõi lỗi sau triển khai](bai_cv7.07_theo_doi_loi_sau_trien_khai.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Phải chọn mốc đến cụ thể. B là mốc kết thúc, C và D khác đại lượng.
2. **B**. Thông lượng là tốc độ công việc. A, C, D không biểu diễn tốc độ xử lý.
3. **C**. Chính sách bỏ khung chờ cũ. A mâu thuẫn, B và D không liên quan.
4. **D**. RSS theo bộ nhớ đang dùng. A và B sai đơn vị, C là trên đĩa.
5. **A**. 110−40=70. B và C là mốc, D cộng sai.
6. **B**. 5/50=10%. A là giữ, C và D sai mẫu.
7. **C**. ceil(0,95×20)=19. A, B, D sai vị trí.
8. **D**. 30/2=15. A giữ số frame, B nhân, C giữ giây.
9. **A**. Backlog tăng chờ. B, C, D không tự xảy ra.
10. **B**. Tệp không chịu gánh live tương đương. A, C và D vượt phạm vi đo.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Không phải đợi, cả hai giữ 10 và p95 là 20 ms.

```python
for latest in (False, True):
    latencies, dropped = simulate(arrivals, duration, latest)
    assert dropped == 0 and percentile(latencies, 0.95) == 20
```

#### Bài 2 – Trung bình

Resize trong work và tính thời gian resize vào bước xử lý. Chạy nhiều lần cùng CPU và ghi kích thước thực của frame được xử lý.

#### Bài 3 – Thử thách

Gắn ID nguồn, timestamp đến và thời điểm hoàn thành. Đối chiếu frame mất với khoảng thời gian sự kiện. So hai chính sách trên cùng nguồn.
