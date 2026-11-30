# Bài CV3.10 – Đánh giá detector và tracker trên dữ liệu thật

> **CV3 · 2 buổi** · Buổi 1 chốt quy tắc chấm và chạy đầu vào MOT17. Buổi 2 đọc bảng lỗi và khoanh frame để kiểm tra.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Chia dữ liệu theo nguồn camera và giữ các bản phát hiện của cùng video trong cùng nhóm.
- Lập bảng bỏ sót và đổi ID theo kích thước, độ che, ánh sáng và camera.
- Đọc mẫu số của mỗi tỷ lệ và truy từ kết quả về frame cùng ID chuẩn.
- Thiết kế phép thử giữ cố định detector khi so tracker và giữ cố định tracker khi so đầu vào phát hiện.

## Ôn nhanh kiến thức cần có

CV3.2 ghép hộp theo IoU. CV3.6 đánh giá theo clip và truy thời điểm lỗi. CV3.8 định nghĩa recall theo kích thước. CV3.9 phân biệt đổi ID với IDF1 và HOTA.

## Mở đầu

Bạn nhận một báo cáo “recall 80%” cho hệ thống theo dõi người. Camera thứ nhất đủ sáng và thấy người gần. Camera thứ hai có người nhỏ ở xa, nhiều lần bị che. Khi phải chọn 20 frame để kiểm tra thủ công, con số chung không cho biết nên bắt đầu ở đâu.

## Trực giác

Hãy xem báo cáo như bảng giao ca. Mỗi dòng nên cho biết ca nào, đã gặp bao nhiêu người, bỏ sót bao nhiêu và đổi tên bao nhiêu lần khi người vẫn đang được thấy. Có dòng chỉ gặp một người, có dòng gặp hàng trăm. Hai tỷ lệ giống nhau chưa nói rằng bằng chứng ở hai dòng mạnh như nhau.

## Lý thuyết chi tiết

### Thuật ngữ

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Evaluation slice | Nhóm phân tích lỗi | Tập các mẫu có cùng điều kiện đã định trước. | Người thấp dưới 6% chiều cao ảnh. |
| Visibility | Tỷ phần nhìn thấy | Tỷ phần vật chuẩn được thấy trong ảnh, từ 0 đến 1 theo MOT17. | `0.4` biểu thị thấy khoảng 40%. |
| Support | Số mẫu | Số cơ hội hợp lệ làm mẫu số của một đại lượng. | Nhóm nhỏ có 30 hộp chuẩn. |
| Group split | Chia theo nguồn | Giữ toàn bộ dữ liệu liên quan cùng nguồn trong một tập. | Bản DPM và FRCNN của video 02 cùng thuộc một tập. |
| Operating point | Điểm vận hành | Cấu hình ngưỡng dùng để giữ và ghép dự đoán. | Chấm ở IoU 0,5 sau khi nhận đầu ra detector. |
| Error review | Rà soát ca lỗi | Quay lại frame và đối chiếu dự đoán với nhãn. | Mở frame 87 của camera 04 sau một lần đổi ID. |

### Chọn đơn vị và quy tắc trước khi đo

| Nhóm | Quy tắc trong bài | Đơn vị được đếm |
|---|---|---|
| Kích thước | Hộp nhỏ nếu chiều cao hộp dưới 6% chiều cao ảnh. | Hộp người chuẩn trên một frame. |
| Che khuất | Che nhiều nếu tỷ phần nhìn thấy dưới 0,5. | Hộp người chuẩn trên một frame. |
| Ánh sáng | Gán `ngày` hoặc `đêm` theo mô tả của chuỗi. | Hộp người chuẩn thuộc chuỗi đó. |
| Camera | Mỗi mã đoạn nguồn được xem là một camera trong ví dụ. | Hộp người chuẩn thuộc đoạn nguồn đó. |

Một hộp có thể thuộc bốn hàng vì bốn trục trả lời bốn câu hỏi. Ví dụ hộp cao 50 pixel trên ảnh cao 1.080 pixel chiếm $50/1080\approx4{,}63\%$, thuộc nhóm nhỏ. Nếu có 30 hộp nhỏ và 18 hộp ghép đúng, recall của nhóm là $18/30=0{,}6$. Ở một nhóm có 25 lần cùng một vật được ghép ở cả hai frame liên tiếp, 3 lần dùng ID khác thì tỷ lệ đổi trên cơ hội liên tiếp là $3/25=0{,}12$. Hai tỷ lệ không có đơn vị, mẫu số lần lượt là số hộp chuẩn và số cặp frame đủ điều kiện. Nhóm của một lần chuyển được lấy theo frame sau.

Tracker trong bài phát lại các hộp đầu vào với ID và dùng IoU để nối. Vì giữ nguyên hộp, bước chấm định vị chỉ cần một lượt ghép cho cả detector lẫn tracker. Khi dùng tracker có hộp dự đoán riêng, chấm detector trên hộp đầu vào và tracker trên hộp đầu ra tương ứng. Bộ chấm ở đây chọn cặp theo IoU giảm dần và đếm đổi ID ở hai frame liên tiếp cùng khớp. Một lần đổi qua khoảng mất bám nằm ngoài mẫu số này. Với báo cáo chuẩn MOT17, dùng quy trình lọc nhãn và ghép của TrackEval để lấy IDSW, IDF1 và HOTA. [Định dạng và quy tắc MOTChallenge](https://arxiv.org/abs/2010.07548) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

```text
Video nguồn → phát hiện công khai → tracker gán ID
                    ↓                    ↓
                ghép nhãn → bỏ sót và đổi ID liên tiếp
                                   ↓
                   bảng theo nhóm → frame cần rà soát
```

## Thực hành Colab trên MOT17

Tải `MOT17Labels.zip` từ mục Downloads của MOTChallenge và đưa tệp vào thư mục làm việc của Colab. Chỉ dùng gói nhãn khoảng 10 MB. Các ô không tải khung hình hoặc chạy lại detector. Dữ liệu đầu vào là phát hiện FRCNN công khai và nhãn người đi bộ từ bốn đoạn thật. Mỗi đoạn dùng 120 frame đầu, cấu hình cố định và không có bước ngẫu nhiên. Mô tả chuỗi 02, 05 là cảnh ban ngày, 04, 10 là cảnh ban đêm. [Gói nhãn MOT17](https://motchallenge.net/data/MOT17/) · [Mô tả cảnh MOT17](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_362/supplementary362.pdf)

### Ô 1 – Đọc đúng tệp và cột

Đầu vào là tệp ZIP. Với `det.txt`, đọc bốn cột hộp và giữ tất cả phát hiện được cung cấp. Với `gt.txt`, nhãn người hợp lệ có lớp 1 và cờ giữ bằng 1. Lưu riêng các hộp khác cho quy tắc bỏ qua trong bài. In số frame cần chấm và số dòng hộp detector đã đọc trong mỗi đoạn.

```python
import csv
from collections import defaultdict
from configparser import ConfigParser
from pathlib import Path
from zipfile import ZipFile

archive_path = Path('MOT17Labels.zip')
lights = {'02': 'ngày', '04': 'đêm', '05': 'ngày', '10': 'đêm'}
frame_limit = 120


def xyxy(row):
    x, y, w, h = map(float, row[2:6])
    return x, y, x + w, y + h


def read_rows(archive, member, limit):
    lines = archive.read(member).decode('utf-8-sig').splitlines()
    return [row for row in csv.reader(lines)
            if row and 1 <= int(row[0]) <= limit]


clips = {}
with ZipFile(archive_path) as archive:
    for camera, light in lights.items():
        prefix = f'train/MOT17-{camera}-FRCNN'
        info = ConfigParser()
        info.read_string(archive.read(f'{prefix}/seqinfo.ini').decode())
        height = info.getint('Sequence', 'imHeight')
        limit = min(frame_limit, info.getint('Sequence', 'seqLength'))
        detector, ground_truth, ignored = (defaultdict(list) for _ in range(3))
        for row in read_rows(archive, f'{prefix}/det/det.txt', limit):
            detector[int(row[0])].append(xyxy(row))
        for row in read_rows(archive, f'{prefix}/gt/gt.txt', limit):
            frame, box = int(row[0]), xyxy(row)
            if int(row[6]) == 1 and int(row[7]) == 1:
                ground_truth[frame].append((int(row[1]), box, float(row[8])))
            else:
                ignored[frame].append(box)
        clips[camera] = (light, height, limit, detector, ground_truth, ignored)
        print(camera, light, limit, sum(map(len, detector.values())))
```

```text
02 ngày 120 1681
04 đêm 120 3167
05 ngày 120 362
10 đêm 120 1683
```

### Ô 2 – Nối hộp thành track

Sau Ô 1. Ghép tham lam theo IoU lớn nhất còn hợp lệ. Cặp nối track yêu cầu IoU từ 0,3. Cho track sống qua tối đa một frame không đo với `max_gap=1`. Giữ hộp cuối của track để ghép và chỉ phát ID khi có hộp trong frame hiện tại. Mỗi camera khởi tạo tracker mới.

```python
def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def match(left, right, threshold):
    candidates = []
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            score = iou(a, b)
            if score >= threshold:
                candidates.append((-score, i, j))
    pairs, used_right = {}, set()
    for _, i, j in sorted(candidates):
        if i not in pairs and j not in used_right:
            pairs[i] = j
            used_right.add(j)
    return pairs


def track(detections, last_frame, max_gap=1):
    active, output, next_id = {}, {}, 1
    for frame in range(1, last_frame + 1):
        active = {i: entry for i, entry in active.items()
                  if frame - entry[0] <= max_gap + 1}
        ids = sorted(active)
        current = detections.get(frame, [])
        pairs = match([active[i][1] for i in ids], current, 0.3)
        assigned = {j: ids[i] for i, j in pairs.items()}
        output[frame] = []
        for j, box in enumerate(current):
            identity = assigned.get(j)
            if identity is None:
                identity = next_id
                next_id += 1
            active[identity] = (frame, box)
            output[frame].append((identity, box))
    return output


demo = {1: [(0, 0, 4, 4)], 3: [(1, 0, 5, 4)]}
print([items[0][0] if items else None
       for items in track(demo, 3).values()])
```

```text
[1, None, 1]
```

### Ô 3 – Tạo dòng lỗi của mỗi hộp chuẩn

Sau Ô 2. Chấm IoU từ 0,5. Hộp dự đoán không ghép được tính FP, trừ khi có IoU từ 0,5 với một hộp được đưa vào nhóm bỏ qua ở Ô 1. Ưu tiên ghép hộp người chuẩn trước. Lưu FP theo camera, vì hộp FP chưa có kích thước hoặc độ che của vật chuẩn. Cột `pair` chỉ đúng khi cùng ID chuẩn có hộp khớp cả frame trước và hiện tại.

```python
def evaluate(clips, max_gap=1):
    records, fp_by_camera = [], {}
    for camera, clip in clips.items():
        light, height, limit, detector, ground_truth, ignored = clip
        results = track(detector, limit, max_gap)
        previous, fp = {}, 0
        for frame in range(1, limit + 1):
            truth = ground_truth.get(frame, [])
            pred = results[frame]
            pairs = match([row[1] for row in truth],
                          [row[1] for row in pred], 0.5)
            used_pred = set(pairs.values())
            fp += sum(j not in used_pred and all(
                iou(box, other) < 0.5 for other in ignored.get(frame, []))
                      for j, (_, box) in enumerate(pred))
            current = {}
            for i, (gt_id, box, visible) in enumerate(truth):
                hit = i in pairs
                pred_id = pred[pairs[i]][0] if hit else None
                if hit:
                    current[gt_id] = pred_id
                eligible = hit and gt_id in previous
                records.append(dict(
                    camera=camera, frame=frame, gt_id=gt_id, pred_id=pred_id,
                    light=light, size='nhỏ' if box[3] - box[1] < 0.06 * height
                    else 'còn lại', cover='che nhiều' if visible < 0.5
                    else 'còn lại', hit=hit, pair=eligible,
                    switch=eligible and previous[gt_id] != pred_id,
                ))
            previous = current
        fp_by_camera[camera] = fp
    return records, fp_by_camera


records, fp_by_camera = evaluate(clips)
print('FP theo camera:', fp_by_camera)
```

```text
FP theo camera: {'02': 14, '04': 7, '05': 6, '10': 226}
```

### Ô 4 – In bảng và lưu địa chỉ ca lỗi

Sau Ô 3. In số hộp chuẩn, số bỏ sót, số cơ hội liên tiếp và số lần đổi. Xuất một CSV gồm toàn bộ hộp chuẩn và cờ lỗi để lọc theo `camera`, `frame` và `gt_id`. Đầu ra này dùng để chọn ca mở lại bằng ảnh hoặc video gốc.

```python
def ratio(num, den):
    return f'{num / den:.3f}' if den else 'NA'


def summarize(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    for group, items in sorted(groups.items()):
        gt = len(items)
        hit = sum(row['hit'] for row in items)
        pair = sum(row['pair'] for row in items)
        changed = sum(row['switch'] for row in items)
        print(field, group, gt, gt - hit, ratio(hit, gt),
              pair, changed, ratio(changed, pair), sep=' | ')


print('Trục | Nhóm | GT | FN | Recall | Cặp | Đổi | Tỷ lệ đổi')
for field in ('size', 'cover', 'light', 'camera'):
    summarize(records, field)

with open('cv3_mot17_errors.csv', 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
```

```text
Trục | Nhóm | GT | FN | Recall | Cặp | Đổi | Tỷ lệ đổi
size | còn lại | 10480 | 4702 | 0.551 | 5593 | 50 | 0.009
size | nhỏ | 549 | 440 | 0.199 | 62 | 25 | 0.403
cover | che nhiều | 4579 | 4457 | 0.027 | 83 | 4 | 0.048
cover | còn lại | 6450 | 685 | 0.894 | 5572 | 71 | 0.013
light | ngày | 3946 | 2360 | 0.402 | 1533 | 9 | 0.006
light | đêm | 7083 | 2782 | 0.607 | 4122 | 66 | 0.016
camera | 02 | 2967 | 1737 | 0.415 | 1195 | 2 | 0.002
camera | 04 | 4947 | 1967 | 0.602 | 2921 | 0 | 0.000
camera | 05 | 979 | 623 | 0.364 | 338 | 7 | 0.021
camera | 10 | 2136 | 815 | 0.618 | 1201 | 66 | 0.055
```

### Đọc bảng

Nhóm nhỏ có recall 0,199 và 25 lần đổi trên 62 cặp. Nhóm còn lại có recall 0,551 và mẫu số đổi lớn hơn nhiều, 5.593 cặp. Lọc CSV đồng thời theo camera và kích thước để xem xu hướng có lặp lại. Chọn một dòng `hit=False` và một dòng `switch=True`. Với dòng đổi ID, xem cả frame hiện tại và liền trước. Khi so ngày với đêm, lưu ý nguồn, góc nhìn, mật độ và chuyển động camera cũng khác. Kết quả mô tả bốn đoạn đã chọn. Để đo tác động của ánh sáng, cần thêm clip hoặc so các cảnh tương đương về góc nhìn và mật độ.

## Lỗi thường gặp

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Validation và test có ba hậu tố của cùng video | Tách bằng mã nguồn `MOT17-XX`, trước khi chọn hậu tố detector hoặc cắt frame. |
| Tỷ lệ đổi hiển thị 0 khi cột cặp bằng 0 | Ghi `NA` vì chưa quan sát được cơ hội đổi. |
| Cộng mọi dòng của cả bảng thành tổng | Cộng trong một trục duy nhất. Mỗi trục đếm lại cùng tập hộp chuẩn. |
| Chỉ nhìn tỷ lệ đổi giảm sau khi sửa tracker | Đọc cùng số cặp và recall. Tracker bỏ nhiều vật có thể làm giảm cơ hội quan sát đổi ID. |

## Ứng dụng trong thực tế

- Đo lưu lượng ở cửa hàng theo camera, khung giờ và mật độ người.
- Theo dõi hộp hàng theo ca sản xuất và kích thước, rồi rà các ca bị che bởi tay thao tác.
- Chấm theo dõi động vật theo camera quan sát và điều kiện sáng, giữ nguyên vị trí lấy mẫu giữa các lần so.

## Tóm tắt

- Chia theo nguồn, xác định nhóm trước khi nhìn kết quả.
- Dùng cùng điều kiện đầu vào và quy tắc chấm giữa các lần so sánh.
- Ghi mẫu số cho recall và đổi ID liên tiếp.
- Giữ địa chỉ lỗi gồm nguồn, frame và ID để mở lại.

```text
Chia nguồn → chấm cùng quy tắc → đếm theo nhóm → xem ca lỗi → thử thay đổi
```

## Trắc nghiệm

### Nhớ và hiểu

1. Mẫu số recall hộp nhỏ là gì? A. Tất cả hộp dự đoán. B. Hộp chuẩn nhỏ. C. Số camera. D. Số ID dự đoán.
2. Cột visibility của MOT17 biểu thị gì? A. FPS. B. Confidence detector. C. Tỷ phần vật nhìn thấy. D. Độ sáng trung bình.
3. Ba hậu tố DPM, FRCNN và SDP của mã 02 cùng thuộc đâu khi chia tập? A. Cùng nhóm nguồn. B. Ba nhóm độc lập. C. Cùng lớp dự đoán. D. Cùng track ID.
4. Khi cột `Cặp` bằng 0, tỷ lệ đổi nên ghi gì? A. 100%. B. 0,5. C. 0%. D. `NA`.

### Vận dụng

5. Nhóm che nhiều có 80 hộp chuẩn và 28 FN. Recall bằng bao nhiêu? A. 0,35. B. 0,65. C. 0,28. D. 0,80.
6. Một camera có 3 lần đổi trên 60 cặp đủ điều kiện. Tỷ lệ là gì? A. 0,05. B. 0,20. C. 0,60. D. 3,0.
7. Hộp cao 40 pixel trên ảnh cao 1.000 pixel được xếp nhóm nào? A. Đêm. B. Còn lại. C. Nhỏ. D. Che nhiều.
8. `pred_id` của một vật lần lượt là `1, None, 2`. Cột `switch` ở frame 3 theo Ô 3 là gì? A. `True`. B. 2. C. `None`. D. `False`.

### Phân tích

9. Camera ban đêm có recall thấp hơn và cảnh đông hơn. Kết luận nào phù hợp? A. Ánh sáng là nguyên nhân duy nhất. B. Giữ nhận xét trên mẫu quan sát và so thêm cảnh tương đương. C. Tracker luôn tốt hơn ban ngày. D. Có thể bỏ qua mật độ.
10. Muốn đo tác động của `max_gap`, giữ gì giữa hai lần chạy? A. Phát hiện, clip và quy tắc chấm. B. Chỉ số cuối cùng. C. Chỉ cùng số frame. D. Chỉ cùng số ID.

## Thực hành

### Bài 1 – Cơ bản

In số FN và tỷ lệ đổi của camera 04 từ `records`. Gợi ý lọc `camera`, rồi dùng `summarize` hoặc tính lại bằng `sum`.

```python
camera = '04'
# TODO: lấy các hàng camera này rồi gọi summarize.
```

### Bài 2 – Trung bình

Trên bốn đoạn MOT17 của Ô 1, chạy hai lần với `max_gap=0` và `max_gap=1`. Giữ các phát hiện công khai và quy tắc chấm cố định. Báo recall, số cặp và số lần đổi ở từng camera. Gợi ý đọc hai bảng cùng hàng vì số hộp đầu ra của tracker minh họa giữ nguyên. [Gói nhãn MOT17](https://motchallenge.net/data/MOT17/)

```python
for max_gap in (0, 1):
    # TODO: chạy evaluate và in báo cáo từng camera.
    pass
```

### Bài 3 – Thử thách

Tạo một báo cáo ngắn cho hai cấu hình tracker trên cùng dữ liệu chưa dùng để chọn cấu hình. Tự chấm theo bốn điều kiện gồm nguồn tách biệt, bảng có mẫu số, báo sai khác sau khoảng mất bám và trích hai địa chỉ ca lỗi để người khác kiểm lại.

```python
held_out_cameras = []  # TODO: chọn nguồn giữ lại.
for max_gap in (0, 1):
    # TODO: chấm trên nguồn giữ lại và lưu địa chỉ ca lỗi.
    pass
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vì sao chia theo nguồn camera? | Các frame cùng nguồn thường rất giống nhau. |
| Cột GT cho biết gì? | Số hộp chuẩn thuộc nhóm. |
| Đổi ID liên tiếp dùng mẫu số nào? | Số cặp frame liền nhau cùng ghép một ID chuẩn. |
| Dùng gì để tìm lại ca lỗi? | Camera, frame và ID chuẩn. |
| So tracker cần giữ gì? | Phát hiện, clip và quy tắc chấm. |

## Đọc thêm

CV4.1 chuyển từ hộp sang mặt nạ. Khi hộp vẫn khớp nhưng đường viền mới quyết định lượng vật liệu cần cắt, cần ghi nhãn và chấm ở đơn vị nào?

## 🔒 Đáp án và lời giải

1. **B.** Mẫu số là hộp nhỏ chuẩn. A gồm cả hộp thừa, C và D đếm đơn vị khác.
2. **C.** Visibility là phần vật nhìn thấy. A là tần số, B là điểm mô hình, D là đặc tính ánh sáng.
3. **A.** Ba tệp dùng cùng video. B gây trùng nguồn, C và D nhầm nguồn với lớp hoặc định danh.
4. **D.** Không có cơ hội quan sát nên dùng `NA`. A, B và C tự gán giá trị cho mẫu số 0.
5. **B.** Có 52 TP nên recall là $52/80=0{,}65$. A là tỷ lệ bỏ sót. C và D chỉ lặp lại các số đếm với cách đặt dấu thập phân khác.
6. **A.** $3/60=0{,}05$. B và C không bằng tỷ lệ này, D là số lần đếm chưa chia.
7. **C.** $40/1000=0{,}04$ nhỏ hơn 0,06. A thuộc ánh sáng, B là phía còn lại của ngưỡng, D cần visibility.
8. **D.** Frame 2 chưa ghép, nên frame 3 chưa đủ điều kiện. A đếm đổi qua khoảng trống, B là ID, C là ký hiệu thiếu hộp.
9. **B.** Ánh sáng và mật độ cùng thay đổi. A và D bỏ qua biến đi cùng. C suy rộng sang tracker từ thông tin recall của detector.
10. **A.** Chỉ thay `max_gap`. B là kết quả đo, còn C và D chưa bảo đảm so trên cùng dữ liệu và điều kiện.

### Lời giải thực hành

- **Bài 1.** `summarize([row for row in records if row['camera'] == '04'], 'camera')` cho 1.967 FN và 0 lần đổi trên 2.921 cặp, tỷ lệ 0,000.
- **Bài 2.** Gọi `rows, _ = evaluate(clips, max_gap=max_gap)`, sau đó `summarize(rows, 'camera')`. `GT`, `FN`, recall và số cặp giữ nguyên vì hai cấu hình phát cùng hộp ở cùng frame. Camera 10 có 57 lần đổi với `max_gap=0` và 66 lần với `max_gap=1`. Ba đoạn còn lại giữ nguyên số lần đổi.
- **Bài 3.** Ví dụ dùng 02 và 04 để chọn cấu hình, giữ 05 và 10 để báo cáo. Tính thêm lần đổi trong các cặp phát hiện liên tiếp của cùng ID chuẩn có khoảng trống lớn hơn một frame, kèm số cặp đủ điều kiện. Giữ `frame_trước`, `frame_sau`, ID chuẩn và hai ID dự đoán để người đọc kiểm tra.
