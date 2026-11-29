# Bài CV3.2 – NMS, Precision, Recall và mAP

> **CV3 · 2 buổi** · Buổi 1 lọc hộp trùng. Buổi 2 ghép nhãn chuẩn và tính điểm theo thứ hạng.

## Sau bài này bạn có thể

- Chạy NMS theo từng ảnh, từng lớp và giải thích khi hai vật gần nhau bị gộp.
- Ghép dự đoán với nhãn chuẩn mỗi vật tối đa một lần.
- Tính precision, recall, AP và mAP bằng ví dụ có phát hiện trùng và vật bỏ sót.
- Phân biệt ngưỡng confidence, IoU của NMS và IoU khi chấm.

## Ôn nhanh

CV3.1 tính IoU. Bài 2.5 đã phân biệt precision với recall trong phân loại. Với detection, vị trí hợp lệ cũng là điều kiện để ghép.

## Tình huống thực tế

Máy trả ba hộp quanh một kiện và không khoanh kiện bên cạnh. Giao diện cần gỡ hộp trùng. Người đánh giá còn phải ghi nhận kiện bị bỏ sót. Hai việc dùng IoU với hai cặp hộp khác nhau.

## Trực giác

NMS giống chọn phiếu có điểm cao nhất rồi gạt các phiếu đang nói về cùng một vùng. Khi chấm, có một danh sách riêng những vật thật. Mỗi vật thật chỉ nhận một dấu đã tìm thấy. Hai phiếu cùng nói đúng một kiện vẫn chỉ tìm thấy một kiện.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| NMS · Non-Maximum Suppression | Loại dự đoán chồng lấn điểm thấp | Giữ hộp 0,92, bỏ hộp 0,70 của cùng lớp nếu IoU cao. |
| TP · FP · FN | Đúng · báo nhầm · bỏ sót | Hộp ghép đúng, hộp dư hoặc nhãn chuẩn chưa ghép. |
| PR curve | Đường precision–recall | Đi qua các mức khi nhận lần lượt dự đoán theo điểm. |
| AP · Average Precision | Precision tổng hợp theo recall | Giá trị nội suy trên một lưới recall cố định. |
| mAP · mean Average Precision | AP trung bình | Lấy trung bình qua lớp, và qua ngưỡng IoU nếu chỉ số yêu cầu. |

### NMS và ba ngưỡng khác nhau

Hard NMS (NMS loại trực tiếp) sắp xếp hộp giảm dần theo score, giữ hộp đầu và xóa các hộp còn lại có IoU **lớn hơn** ngưỡng với hộp đó. Lặp tới hết. Ví dụ A có điểm 0,90, B có 0,80 và IoU(A,B)=0,75. Với ngưỡng 0,5, giữ A, bỏ B. Với ngưỡng 0,8, cả hai có thể còn. Khi hai vật thật cùng lớp đứng sát, ngưỡng thấp dễ loại nhầm một vật. NMS theo lớp giữ cơ hội cho các hộp khác lớp ở cùng vùng. NMS gộp lớp cũng tồn tại và có mục tiêu khác.

| Ngưỡng | So sánh | Tác động |
|---|---|---|
| Confidence | Điểm của một hộp | Bỏ dự đoán thấp trước khi hiển thị. |
| IoU của NMS | Hai hộp dự đoán | Quy định mức chồng để loại hộp trùng. |
| IoU khi chấm | Dự đoán và nhãn chuẩn | Quy định vị trí đủ khớp để tính TP. |

### Ghép một-một và đọc điểm

Với một lớp, sắp dự đoán trên mọi ảnh theo score. Với mỗi dự đoán, tìm hộp chuẩn cùng ảnh, cùng lớp, chưa ghép và IoU lớn nhất. Nếu IoU đạt ngưỡng, đánh dấu TP và dùng hộp chuẩn đó một lần. Nếu chưa đạt, là FP. Sau lượt này, hộp chuẩn chưa ghép là FN. Nhãn đúng nhưng hộp quá lệch vẫn là FP theo quy tắc đó. Ảnh không có vật vẫn cần giữ trong tập chấm để tính dự đoán nhầm.

`P=TP/(TP+FP)` và `R=TP/(TP+FN)`. Các biến là số hộp hoặc số vật trong phạm vi lớp đang chấm. Hai tỉ lệ không có đơn vị. Với 3 vật thật, thứ tự là `TP, FP, TP`. Sau hộp cuối, precision `2/3`, recall `2/3` vì còn một vật bỏ sót. Ở vị trí đầu tiên, precision 1 và recall `1/3`. Thay ngưỡng confidence khiến ta dừng ở các vị trí khác trên chuỗi.

### Từ PR đến AP và mAP

Trong bài, lấy 101 mốc recall từ 0 đến 1. Tại mốc `r`, lấy precision cao nhất trong các điểm có recall ít nhất `r`. Nếu không đạt recall đó, dùng 0. AP là trung bình 101 giá trị này. Với chuỗi ở trên, 34 mốc từ 0 đến 0,33 có precision nội suy 1. 33 mốc tiếp theo từ 0,34 đến 0,66 có `2/3`. Các mốc còn lại bằng 0. AP là `(34+33×2/3)/101=56/101≈0,554`.

`mAP@0.50` tính AP ở IoU chấm 0,50 rồi trung bình các lớp có nhãn thật. Ví dụ hai lớp có AP 0,60 và 0,80 thì mAP bằng 0,70. COCO thường báo AP trung bình qua IoU 0,50, 0,55 đến 0,95. Bản minh họa dưới dùng quy tắc một-một và nội suy 101 điểm. Công cụ COCO chính thức còn xử lý nhãn crowd, giới hạn số phát hiện và nhóm kích thước. [Mã COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Mỗi ô ghi rõ dữ liệu và bước cần chạy trước.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install numpy matplotlib scikit-image
```

### Ô 1 – Nạp thư viện và định nghĩa IoU

Ô đầu tiên. Dùng hộp xyxy đơn vị pixel như CV3.1.

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2-x1) * max(0, y2-y1)

def iou(a, b):
    shared = (max(a[0], b[0]), max(a[1], b[1]),
              min(a[2], b[2]), min(a[3], b[3]))
    intersection = area(shared)
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0
```

### Ô 2 – Tự viết NMS theo ảnh và lớp

Sau Ô 1. Mỗi dòng gồm mã ảnh, lớp, điểm và hộp. Ví dụ có hai hộp trùng lớp, một hộp khác lớp cùng vị trí.

```python
def nms(rows, threshold):
    pending = sorted(rows, key=lambda row: row[2], reverse=True)
    kept = []
    while pending:
        image, cls, score, box = pending.pop(0)
        kept.append((image, cls, score, box))
        pending = [
            row for row in pending
            if row[:2] != (image, cls) or iou(row[3], box) <= threshold
        ]
    return kept

overlap = [
    ("a", 0, 0.90, (0, 0, 4, 4)),
    ("a", 0, 0.80, (0, 0, 3, 4)),
    ("a", 1, 0.70, (0, 0, 4, 4)),
]
for threshold in (0.5, 0.8):
    print(threshold, [row[2] for row in nms(overlap, threshold)])
```

```text
0.5 [0.9, 0.7]
0.8 [0.9, 0.8, 0.7]
```

### Ô 3 – Ghép một-một theo điểm

Sau Ô 1. Bộ dữ liệu tự tạo có ba vật lớp 0 và một vật lớp 1. Có một hộp lớp 0 lặp vật đầu và một vật lớp 0 bị bỏ sót.

```python
def precision_recall(truth, predictions, cls, threshold):
    selected = [(image, box) for image, label, box in truth if label == cls]
    ordered = sorted((row for row in predictions if row[1] == cls),
                     key=lambda row: row[2], reverse=True)
    matched = set()
    flags = []
    for image, _, _, proposal in ordered:
        choices = [(iou(proposal, box), index)
                   for index, (key, box) in enumerate(selected)
                   if key == image and index not in matched]
        best_iou, index = max(choices, default=(0.0, -1))
        good = index >= 0 and best_iou >= threshold
        if good:
            matched.add(index)
        flags.append(int(good))
    tp = np.cumsum(flags, dtype=int)
    precision = tp / np.arange(1, len(flags)+1)
    recall = tp / len(selected) if selected else np.zeros(len(flags))
    return flags, precision, recall

truth = [
    ("a", 0, (0, 0, 4, 4)), ("b", 0, (0, 0, 4, 4)),
    ("c", 0, (0, 0, 4, 4)), ("a", 1, (8, 0, 12, 4))
]
predictions = [
    ("a", 0, 0.95, (0, 0, 4, 4)), ("a", 0, 0.90, (0, 0, 4, 4)),
    ("b", 0, 0.80, (0, 0, 3, 4)), ("a", 1, 0.75, (8, 0, 12, 4))
]
flags, precision, recall = precision_recall(truth, predictions, 0, 0.5)
print(flags)
print(np.round(precision, 3).tolist(), np.round(recall, 3).tolist())
```

```text
[1, 0, 1]
[1.0, 0.5, 0.667] [0.333, 0.333, 0.667]
```

### Ô 4 – Tính AP rồi xem ảnh hưởng ngưỡng chấm

Sau Ô 3. Tính mAP trên hai lớp có nhãn chuẩn, với cùng danh sách hộp và hai ngưỡng IoU chấm.

```python
def ap101(precision, recall):
    samples = [
        precision[recall >= r].max(initial=0.0)
        for r in np.linspace(0, 1, 101)
    ]
    return float(np.mean(samples))

def per_class_ap(truth, predictions, threshold):
    scores = []
    for cls in sorted({row[1] for row in truth}):
        _, p, r = precision_recall(truth, predictions, cls, threshold)
        scores.append(ap101(p, r))
    return scores

for threshold in (0.5, 0.8):
    scores = per_class_ap(truth, predictions, threshold)
    average = np.mean(scores)
    per_class = np.round(scores, 3).tolist()
    print(f"IoU {threshold}: AP {per_class}, mAP {average:.3f}")
plt.step(np.r_[0, recall], np.r_[1, precision], where="post")
plt.xlabel("Recall")
plt.ylabel("Precision theo thứ hạng")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.show()
```

```text
IoU 0.5: AP [0.554, 1.0], mAP 0.777
IoU 0.8: AP [0.337, 1.0], mAP 0.668
```

## Phân tích kết quả và lỗi

Trong ví dụ, nâng ngưỡng IoU chấm từ 0,50 lên 0,80 làm mAP từ 0,777 xuống 0,668. Hộp ở ảnh b có IoU 0,75 nên mất lượt ghép. Giữ nguyên dự đoán để thấy thay đổi này đến từ chuẩn chấm.

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Hộp của hai ảnh triệt nhau | Gom NMS theo mã ảnh. |
| Một vật thật tính hai TP | Lưu danh sách hộp chuẩn đã ghép trong lượt chấm. |
| Precision tốt nhưng recall thấp | Đếm nhãn chuẩn chưa ghép và thử đọc PR ở ngưỡng confidence khác. |
| So mAP của hai báo cáo thấy chênh lớn | Đọc ngưỡng IoU, tập chấm và quy ước nội suy; so theo cùng giao thức. |

## Ứng dụng thực tế

- Kiểm tra hàng dùng NMS để giảm cảnh báo trùng cùng vùng.
- Đếm quả ưu tiên recall khi bỏ sót ảnh hưởng ước lượng sản lượng.
- Xếp vị trí lấy hàng đánh giá thêm AP ở ngưỡng IoU chặt để xem độ khít hộp.

## Tóm tắt

1. NMS so dự đoán với dự đoán trong một ảnh.
2. Chấm detection ghép dự đoán với nhãn chuẩn mỗi vật tối đa một lần.
3. PR đi qua các vị trí khi nhận dự đoán theo điểm.
4. AP tổng hợp theo recall. mAP tổng hợp các AP.

```text
Dự đoán → confidence → NMS → hộp giữ
Hộp + nhãn chuẩn → ghép một-một → TP/FP/FN → PR → AP → mAP
```

## Trắc nghiệm

### Nhớ và hiểu

1. NMS giữ ứng viên nào trước? **A.** Điểm cao nhất · **B.** Hộp lớn nhất luôn · **C.** Hộp ở trái nhất · **D.** Ảnh đầu tiên
2. IoU khi chấm so cặp nào? **A.** Hai dự đoán · **B.** Dự đoán và nhãn chuẩn · **C.** Hai ảnh · **D.** Hai confidence
3. Dự đoán thứ hai khớp cùng vật đã dùng. Tính gì? **A.** TP nữa · **B.** FN · **C.** FP nếu không ghép vật khác · **D.** Luôn bỏ khỏi báo cáo
4. Recall đo tỉ lệ nào? **A.** TP/(TP+FP) · **B.** FP/(TP+FP) · **C.** TP/(TP+FN) · **D.** IoU trung bình

### Vận dụng

5. TP=3, FP=1, FN=2. Precision bằng bao nhiêu? **A.** 0,5 · **B.** 0,6 · **C.** 0,75 · **D.** 1
6. Cùng số liệu, recall bằng bao nhiêu? **A.** 0,25 · **B.** 0,6 · **C.** 0,75 · **D.** 0,8
7. Hai hộp cùng lớp và ảnh có IoU 0,75, NMS ngưỡng 0,5. Hộp 0,9 và 0,8. Giữ gì? **A.** Cả hai · **B.** Hộp 0,8 · **C.** Hộp 0,9 · **D.** Không hộp nào
8. Hai lớp có AP 0,6 và 0,8. mAP tại cùng ngưỡng bằng gì? **A.** 0,2 · **B.** 0,6 · **C.** 0,7 · **D.** 1,4

### Phân tích

9. Hai vật cùng lớp đứng sát, chỉ còn một hộp. Kiểm tra gì? **A.** NMS có loại hộp thứ hai vì ngưỡng thấp · **B.** Tên tệp ảnh · **C.** Thứ tự màu luôn · **D.** Chỉ tăng confidence
10. Giữ sẵn các hộp score rất cao mới tính AP. Rủi ro chính là gì? **A.** Recall tối đa có thể giảm và PR bị cắt · **B.** IoU tự bằng 1 · **C.** Số ảnh luôn tăng · **D.** Nhãn tự đổi

## Bài tập thực hành

### Bài 1 · NMS trước khi chấm

Sau Ô 4. Dùng NMS 0,5 cho predictions và tính lại AP lớp 0.

```python
# TODO: So AP lớp 0 trước và sau NMS.
```

### Bài 2 · Ghép hộp trên ảnh xu thật

Sau Ô 4. Dùng phần trái trên của ảnh coins. Tự khoanh hai hộp, tạo một hộp lệch và một hộp lặp. Chỉ chấm các vật được gán trong vùng đang xét. [Nguồn coins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins)

```python
# TODO: Vẽ hộp tham chiếu và chạy precision_recall cho ứng viên.
```

### Bài 3 · Ảnh âm có báo nhầm

Sau Ô 4. Đưa một FP từ ảnh không có vật lên đầu thứ hạng. Báo tác động lên AP và giải thích vì sao giữ ảnh âm trong tập chấm.

```python
# TODO: Tạo dự đoán score cao ở mã ảnh không có nhãn và so AP.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| NMS loại hộp theo gì? | Điểm và độ chồng hộp. |
| Mỗi hộp chuẩn được ghép mấy lần? | Tối đa một lần. |
| FN là gì? | Vật chuẩn chưa tìm thấy. |
| AP tổng hợp đường nào? | Precision–recall. |
| COCO AP dùng dải IoU nào? | 0,50 đến 0,95, bước 0,05. |

## Đọc thêm và chuẩn bị bài sau

CV3.3 dùng YOLO để tạo các hộp và điểm này trên ảnh thật. [Tổng quan chỉ số YOLO](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — NMS xếp theo điểm. B, C, D không phải tiêu chí xếp.
2. **B** — B kiểm tra định vị. A dùng ở NMS, C và D sai đối tượng.
3. **C** — Một vật chuẩn chỉ dùng một lần. A đếm trùng, B dành cho vật bỏ sót, D bỏ lỗi.
4. **C** — C chia số vật tìm thấy cho số vật thật. A là precision, B là phần báo nhầm, D đo khớp hộp.
5. **C** — 3/4=0,75. B là recall, A và D không khớp phân số.
6. **B** — 3/5=0,6. A là tỉ lệ FP trong dự đoán, C là precision, D không khớp.
7. **C** — Giữ hộp điểm cao rồi loại hộp chồng mạnh. A bỏ bước lọc, B đảo điểm, D loại cả hộp cao.
8. **C** — Trung bình bằng 0,7. A là chênh, B lấy một lớp, D chưa chia.
9. **A** — A kiểm tra trực tiếp khả năng hộp triệt nhau. B, C không cho biết quyết định NMS, D có thể giảm thêm dự đoán.
10. **A** — Bỏ sớm hộp thấp làm mất các điểm recall cao. B, C, D không do lọc theo score.

### Bài 1 · NMS trước khi chấm

Bỏ một bản sao TP nên precision tăng ở đầu ra vừa đủ điểm.

```python
before = per_class_ap(truth, predictions, 0.5)[0]
after = per_class_ap(truth, nms(predictions, 0.5), 0.5)[0]
print(round(before, 3), round(after, 3))
```

### Bài 2 · Ghép hộp trên ảnh xu thật

Hai vùng dưới đây là hộp vẽ tay minh họa. Mở hình để chỉnh nếu cách khoanh của bạn khác.

```python
from matplotlib.patches import Rectangle

crop = data.coins()[:72, :125]
boxes = [(20, 13, 66, 61), (79, 16, 124, 64)]
labeled = [("crop", 0, box) for box in boxes]
guesses = [("crop", 0, 0.9, boxes[0]), ("crop", 0, 0.8, boxes[0]),
           ("crop", 0, 0.7, (89, 16, 124, 64))]
print(precision_recall(labeled, guesses, 0, 0.5)[0])
fig, ax = plt.subplots()
ax.imshow(crop, cmap="gray")
for x1, y1, x2, y2 in boxes:
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                           edgecolor="lime"))
plt.show()
```

### Bài 3 · Ảnh âm có báo nhầm

FP sớm làm giảm precision ở các mốc recall đã đạt.

```python
extra = [("am", 0, 0.99, (0, 0, 4, 4))]
print(np.round(per_class_ap(truth, predictions + extra, 0.5), 3))
```
