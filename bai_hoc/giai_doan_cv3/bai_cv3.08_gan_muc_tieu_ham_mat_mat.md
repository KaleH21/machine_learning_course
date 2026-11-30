# Bài CV3.8 – Gán mục tiêu và hàm mất mát detection

> **CV3 · 2 buổi** · Buổi 1 gán mẫu dương, âm và bỏ qua. Buổi 2 tính mất mát và kiểm tra recall theo kích thước.

## Mục tiêu bài học

Sau bài này bạn có thể:

- So cách gán mẫu dựa trên hộp neo với cách gán mẫu dựa trên điểm.
- Tính focal loss và đọc tác động của mẫu dễ, mẫu khó.
- Tính mất mát dựa trên GIoU cho hộp lệch, kể cả khi hai hộp rời nhau.
- Đo recall vật nhỏ và ghi số lượng hộp chuẩn của từng nhóm.

## Ôn nhanh kiến thức cần có

CV3.1 dùng hộp `xyxy` và IoU. CV3.2 ghép dự đoán để đánh giá. CV3.4 nêu hộp chuẩn và lớp từ tệp nhãn. CV3.7 giải thích vì sao một ảnh có thể sinh rất nhiều ứng viên.

## Mở đầu

Đố nhanh trước khi học. Một ảnh có một con ốc nhỏ và hàng nghìn vị trí nền. Nếu mạng dự đoán đúng hết nền nhưng luôn bỏ con ốc, tổng số vị trí sai vẫn rất thấp. Ta cần quyết định vị trí nào được dạy dự đoán con ốc và quyết định lỗi nào có ảnh hưởng đủ lớn trong lúc học.

## Trực giác

Trong buổi tập kiểm hàng, người hướng dẫn có thể phát những khung mẫu đủ cỡ, rồi giao trách nhiệm cho khung vừa vật. Cũng có thể đánh dấu các điểm trên bàn và giao việc cho những điểm nằm trên vật. Sau khi giao việc, người hướng dẫn dành nhiều thời gian hơn cho người còn nhầm và yêu cầu họ sửa cả vị trí lẫn loại đồ đã ghi.

## Lý thuyết chi tiết

### Thuật ngữ

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Target assignment | Gán mục tiêu | Quyết định mỗi ứng viên học từ vật chuẩn nào hoặc từ nền. | Neo A học hộp của con ốc. |
| Positive / negative sample | Mẫu dương / mẫu âm | Mẫu dương học vật đã gán, mẫu âm học nền. | Điểm ở tâm ốc là dương, điểm ngoài vật là âm. |
| Ignore | Bỏ qua | Loại ứng viên khỏi thành phần mất mát đang xét. | Neo có IoU trung gian, chưa đủ chắc để gán dương hay âm. |
| Anchor-free detector | Bộ phát hiện không dùng hộp neo | Đầu dự đoán không cần khung mẫu đặt trước tại mỗi điểm. | FCOS dự đoán khoảng cách tới bốn cạnh từ điểm trên vật. |
| Focal loss | Hàm mất mát tập trung | Giảm ảnh hưởng tương đối của các dự đoán dễ đã đúng. | Nền có xác suất đúng 0,95 góp ít hơn nền khó. |
| Box regression | Hồi quy hộp | Học ước lượng tọa độ hoặc độ lệch của hộp. | Dịch cạnh phải thêm hai pixel. |
| Generalized IoU (GIoU) | IoU tổng quát | Bổ sung khoản phạt theo vùng trống trong hình chữ nhật bao hai hộp. | Hai hộp rời xa có GIoU thấp. |

### Từ nhãn chuẩn đến loss

Với neo, một quy tắc minh họa là dương khi IoU từ 0,5 trở lên, âm khi dưới 0,4, bỏ qua phần giữa. Mỗi neo dương được gán một vật chuẩn, chẳng hạn vật có IoU lớn nhất. Một số bộ gán thêm bước bảo đảm vật có ít nhất một ứng viên. Ngưỡng và quy tắc bảo đảm thay đổi theo kiến trúc.

Với điểm, một quy tắc đơn giản là điểm nằm hẳn trong hộp thì dương. Nó có thể học bốn khoảng cách trái, trên, phải và dưới. Nếu một điểm nằm trong nhiều hộp, cần quy tắc phân xử. FCOS dùng hộp diện tích nhỏ hơn khi có nhiều hộp hợp lệ tại một vị trí sau ràng buộc mức đặc trưng. Quy tắc điểm trong hộp ở bài này lược bớt các ràng buộc đó. Ứng viên dương thường đóng góp cả loss lớp lẫn loss hộp. Ứng viên âm đóng góp loss lớp. [Bài báo FCOS](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf)

```text
Hộp chuẩn → gán mục tiêu → dương   → loss lớp và loss hộp
                         → âm      → loss lớp
                         → bỏ qua  → không góp loss
```

### Tính tay focal loss

Với một quyết định nhị phân, gọi $p_t$ là xác suất mô hình gán cho nhãn đúng. Nếu xác suất vật là $p$, thì $p_t=p$ với mẫu dương và $p_t=1-p$ với mẫu âm. Focal loss không có đơn vị, với $γ$ là tham số tập trung và $α_t$ là trọng số của nhãn đang xét.

$$
FL = -\alpha_t(1-p_t)^\gamma \ln(p_t)
$$

Bỏ trọng số lớp bằng cách đặt $α_t=1$ và chọn $γ=2$. Với $p_t=0{,}8$, cross-entropy khoảng 0,223 và hệ số giảm là $0{,}2^2=0{,}04$, nên focal loss khoảng 0,009. Với $p_t=0{,}2$, cross-entropy khoảng 1,609 và hệ số là 0,64, nên focal loss khoảng 1,030. [Bài báo Focal Loss](https://arxiv.org/abs/1708.02002)

### Tính tay GIoU và recall vật nhỏ

Gọi $U$ là diện tích hợp của hai hộp, $C$ là diện tích hình chữ nhật nhỏ nhất bao cả hai hộp, cùng đơn vị pixel vuông. Khi đó $GIoU=IoU-(C-U)/C$ và $L_{box}=1-GIoU$ đều không có đơn vị. Với hộp `(0,0,2,2)` và `(3,0,5,2)`, giao bằng 0, $U=8$, $C=10$, nên loss bằng $1-(-0{,}2)=1{,}2$. Nếu dịch hộp thứ hai sang `(2,0,4,2)`, giao vẫn bằng 0 và loss còn 1,0 vì khoảng trống đã mất. [Bài báo GIoU](https://arxiv.org/abs/1902.09630)

Ở phần đánh giá, chọn một ngưỡng kích thước trước khi nhìn kết quả. Ví dụ bài này gọi vật nhỏ khi diện tích hộp dưới 100 pixel vuông. Với ba hộp nhỏ chuẩn và một hộp ghép đạt ngưỡng IoU, recall nhóm nhỏ là $1/3$. Mẫu số là tất cả hộp chuẩn trong nhóm, gồm cả vật bị bỏ sót. Ngưỡng 100 là quy ước cho bài tập, cần ghi rõ khi báo cáo.

## Thực hành Colab

Dùng Python chuẩn và dữ liệu cố định. Hộp `xyxy` luôn có chiều rộng và chiều cao dương. Các ô chạy tuần tự.

### Ô 1 – So hai cách gán

Đầu vào gồm một hộp chuẩn, ba neo và ba điểm giữa tương ứng. Hai danh sách đầu ra có cùng độ dài nhưng dùng quy tắc khác nhau.

```python
def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter, area(a) + area(b) - inter


def iou(a, b):
    inter, union = overlap(a, b)
    return inter / union


def anchor_label(score):
    if score >= 0.5:
        return 'dương'
    if score < 0.4:
        return 'âm'
    return 'bỏ qua'


target = (0, 0, 6, 6)
anchors = [(0, 0, 6, 6), (2, 0, 8, 7), (7, 0, 13, 6)]
points = [(3, 3), (5, 3.5), (10, 3)]
scores = [iou(box, target) for box in anchors]
print([round(score, 3) for score in scores])
print([anchor_label(score) for score in scores])

# Ví dụ một vật, điểm dương phải nằm hẳn trong hộp.
x1, y1, x2, y2 = target
print(['dương' if x1 < x < x2 and y1 < y < y2 else 'âm'
       for x, y in points])
```

```text
[1.0, 0.444, 0.0]
['dương', 'bỏ qua', 'âm']
['dương', 'dương', 'âm']
```

### Ô 2 – Đọc focal loss

Sau Ô 1. So $γ=0$ và $γ=2$ với hai giá trị xác suất của nhãn đúng. Chặn xác suất bằng một epsilon nhỏ để tránh `log(0)` trong ví dụ tính trực tiếp.

```python
from math import log


def focal_loss(p_true, gamma, alpha=1.0):
    p_true = max(p_true, 1e-12)
    return -alpha * (1 - p_true) ** gamma * log(p_true)


for probability in (0.8, 0.2):
    print(probability, [round(focal_loss(probability, g), 3)
                        for g in (0, 2)])
```

```text
0.8 [0.223, 0.009]
0.2 [1.609, 1.03]
```

### Ô 3 – Tách lỗi phân lớp khỏi lỗi hộp

Sau Ô 2. Dùng các hàm của Ô 1. So hai hộp dự đoán rời hoặc sát cạnh với cùng hộp chuẩn `(0, 0, 2, 2)`.

```python
def giou_loss(a, b):
    inter, union = overlap(a, b)
    enclosing = (min(a[0], b[0]), min(a[1], b[1]),
                 max(a[2], b[2]), max(a[3], b[3]))
    outer = area(enclosing)
    return 1 - (inter / union - (outer - union) / outer)


ref = (0, 0, 2, 2)
for box in ((3, 0, 5, 2), (2, 0, 4, 2)):
    print(iou(ref, box), round(giou_loss(ref, box), 3))
```

```text
0.0 1.2
0.0 1.0
```

### Ô 4 – Đọc recall theo kích thước

Sau Ô 3. Dùng một ảnh giả lập một lớp. Duyệt dự đoán theo điểm rồi ghép mỗi hộp chuẩn tối đa một lần ở IoU từ 0,5. Phân nhóm theo diện tích hộp chuẩn sau khi ghép toàn ảnh.

```python
truth = [(0, 0, 6, 6), (20, 0, 26, 6), (40, 0, 60, 20)]
predictions = [(0.90, (40, 0, 60, 20)), (0.80, (1, 0, 7, 6)),
               (0.70, (24, 0, 30, 6))]

matched = set()
for _, box in sorted(predictions, key=lambda item: -item[0]):
    choices = [(iou(box, gt), i) for i, gt in enumerate(truth)
               if i not in matched]
    score, best = max(choices, default=(0, -1))
    if score >= 0.5:
        matched.add(best)

for label, small in [('nhỏ', True), ('còn lại', False)]:
    group = [i for i, box in enumerate(truth) if (area(box) < 100) == small]
    hits = sum(i in matched for i in group)
    print(label, hits, '/', len(group), hits / len(group) if group else None)
```

```text
nhỏ 1 / 2 0.5
còn lại 1 / 1 1.0
```

Ô 4 đo recall một lớp tại một điểm vận hành. Khi đánh giá thay đổi loss, giữ split, ảnh đầu vào, số lượt học và quy trình chấm cố định. Báo AP và precision cùng recall nếu tăng recall bằng cách giữ thêm nhiều dự đoán.

## Lỗi thường gặp

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Focal loss cho mẫu âm dễ lại lớn | Đưa xác suất của nhãn đúng vào hàm. Với nền đúng thì dùng `1 - p_vat`. |
| Hồi quy hộp nền về tọa độ 0 | Chỉ tính thành phần hồi quy ở các mẫu có vật chuẩn được gán. |
| Tăng số mẫu dương rồi kết luận recall tăng | Đo trên validation chung và kiểm thêm FP hoặc AP. |
| Không có vật nhỏ và báo recall 0 | Ghi nhóm không có mẫu, kèm mẫu số bằng 0. |

## Ứng dụng trong thực tế

- Kiểm tra linh kiện có nhiều nền trống. Theo dõi loss và recall cho nhóm linh kiện nhỏ.
- Đếm quả trên cây với các hộp chồng nhau. Kiểm tra số ứng viên hợp lệ quanh vật bị che.
- Đọc ký hiệu trên tài liệu. Đo riêng các ký hiệu nhỏ và giữ kích thước ảnh cố định giữa hai lần thử.

## Tóm tắt

- Gán mục tiêu tạo mẫu dương, âm và bỏ qua từ nhãn chuẩn.
- Neo dùng khung mẫu. Cách dựa trên điểm có thể dự đoán khoảng cách tới cạnh.
- Focal loss giảm ảnh hưởng của mẫu dễ. GIoU thêm tín hiệu khi hộp rời nhau.
- Recall vật nhỏ cần ngưỡng kích thước, quy tắc ghép và mẫu số rõ ràng.

```text
Nhãn → gán mẫu → loss lớp / loss hộp → dự đoán → recall theo cỡ
```

## Trắc nghiệm

### Nhớ và hiểu

1. Thành phần hồi quy hộp thường áp dụng cho mẫu nào? A. Âm. B. Bỏ qua. C. Dương. D. Mọi nền.
2. FCOS minh họa loại nào? A. Dựa trên điểm. B. Tracker. C. Phân loại toàn ảnh. D. Phân đoạn ngữ nghĩa.
3. Focal loss giảm mạnh hơn với mẫu nào? A. Chưa có nhãn. B. Dễ và đã dự đoán đúng. C. Hộp rời. D. Điểm nằm ngoài ảnh.
4. GIoU cần thêm vùng nào? A. Mask vật. B. Ô lưới gần nhất. C. Toàn ảnh. D. Hình chữ nhật nhỏ nhất bao hai hộp.

### Vận dụng

5. Ở Ô 1, neo IoU 0,45 thuộc nhóm nào? A. Bỏ qua. B. Âm. C. Dương. D. Hai nhóm cùng lúc.
6. Mẫu âm có xác suất vật 0,2. `p_true` bằng bao nhiêu? A. 0,2. B. 0,5. C. 0,8. D. 1,2.
7. Hai hộp giống nhau, `giou_loss` bằng bao nhiêu? A. -1. B. 0. C. 1. D. 2.
8. Một nhóm có 8 hộp chuẩn và 6 hộp khớp. Recall là bao nhiêu? A. 0,25. B. 1,33. C. 0,67. D. 0,75.

### Phân tích

9. Thêm một hộp trùng cho đúng một vật nhỏ đã ghép. Recall nhóm đổi thế nào? A. Tăng. B. Giảm một nửa. C. Giữ nguyên. D. Thành precision.
10. Recall vật nhỏ tăng sau khi vừa đổi loss vừa tăng kích thước ảnh. Cần làm gì để quy hiệu quả cho loss? A. Lặp hai cấu hình chỉ khác loss. B. Bỏ tập validation. C. Đổi cả tập test. D. Đếm mẫu dương thay recall.

## Thực hành

### Bài 1 – Cơ bản

Tính focal loss cho mẫu âm với xác suất vật lần lượt là 0,05 và 0,6. Đổi sang xác suất nhãn đúng trước, sau đó dùng hàm ở Ô 2 với $γ=2$.

```python
for p_object in (0.05, 0.6):
    # TODO: tính xác suất nhãn đúng rồi in loss.
    pass
```

### Bài 2 – Trung bình

Giải nén `MOT17Labels.zip` vào `MOT17Labels/` và mở `gt/gt.txt` của `MOT17-02-FRCNN`. Trên 30 frame đầu, dùng hộp người đi bộ có cờ giữ bằng 1 và lớp 1. Tính số hộp và tỷ lệ hộp có diện tích dưới 2.000 pixel vuông. Đây là bước kiểm tra mẫu số trước khi đánh giá recall. Gợi ý cột 5 và 6 là rộng và cao, cột 7 và 8 lần lượt là cờ và lớp. [Gói nhãn MOT17](https://motchallenge.net/data/MOT17/)

```python
import csv
from pathlib import Path

root = Path('MOT17Labels')
path = root / 'train/MOT17-02-FRCNN/gt/gt.txt'
with path.open() as file:
    for row in csv.reader(file):
        # TODO: lọc theo frame, lớp và cờ rồi đếm theo diện tích.
        pass
```

### Bài 3 – Thử thách

Thêm một vật đúng đè lên một phần vật cũ. Mô tả và cài một quy tắc chọn mục tiêu cho điểm nằm ở cả hai hộp. Tiêu chí tự chấm là mỗi điểm có tối đa một đích, có ca kiểm tra chồng nhau và đầu ra lặp lại được.

```python
def target_for_point(point, boxes):
    # TODO: cài quy tắc phân xử của bạn.
    raise NotImplementedError
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Mẫu dương có gì? | Một vật chuẩn được gán. |
| `p_true` của mẫu âm tính thế nào? | Một trừ xác suất lớp vật. |
| Tăng gamma làm gì với mẫu dễ? | Giảm trọng số tương đối mạnh hơn. |
| GIoU thấy điều gì khi IoU bằng 0? | Khoảng trống trong hình chữ nhật bao. |
| Mẫu số recall nhóm nhỏ là gì? | Số hộp chuẩn nhỏ. |

## Đọc thêm

CV3.9 chuyển từ gán ứng viên trong một ảnh sang ghép đối tượng qua thời gian. Một hộp đến trễ một frame ảnh hưởng việc giữ ID thế nào?

## 🔒 Đáp án và lời giải

1. **C.** Mẫu dương có đích hộp. A và D chỉ học nền. B được bỏ qua.
2. **A.** FCOS dự đoán từ điểm. B cần dữ liệu theo thời gian, C chỉ xuất lớp, D xuất nhãn theo pixel.
3. **B.** Khi xác suất đúng cao, hệ số giảm nhỏ. A không có nhãn để tính. C và D mô tả hình học.
4. **D.** Hình bao cung cấp vùng trống cần phạt. A, B và C không phụ thuộc đúng hai hộp theo định nghĩa.
5. **A.** 0,45 nằm giữa hai ngưỡng. B áp dụng dưới 0,4, C từ 0,5, D trái quy tắc phân loại.
6. **C.** Nhãn đúng là nền nên lấy $1-0{,}2=0{,}8$. A là điểm lớp vật, B không suy ra từ đề, D ngoài miền xác suất.
7. **B.** IoU bằng 1 và vùng trống bằng 0. A, C và D không bằng $1-1$.
8. **D.** Sáu trên tám bằng 0,75. A là phần bỏ sót, B đảo tử mẫu, C không bằng tỷ lệ đề cho.
9. **C.** Mỗi vật chuẩn chỉ được ghép một lần. A đếm trùng, B bỏ một TP đã ghép, D đổi sang đại lượng khác.
10. **A.** Giữ biến khác cố định để so. B và C thay dữ liệu đo, D không đo chất lượng dự đoán.

### Lời giải thực hành

- **Bài 1.** Gọi `focal_loss(1 - p_object, 2)`. Hai giá trị lần lượt khoảng 0,000128 và 0,329865.
- **Bài 2.** Lọc `1 <= int(row[0]) <= 30`, `int(row[6]) == 1` và `int(row[7]) == 1`. Đếm cả nhóm nhỏ bằng `float(row[4]) * float(row[5]) < 2000`. Gói nhãn cho 90 trên 680 hộp, khoảng 13,2%.
- **Bài 3.** Lấy các chỉ số hộp chứa điểm. Dùng `min(indices, key=lambda i: (area(boxes[i]), i), default=None)`. Ví dụ `(3, 3)` nằm trong `(0,0,6,6)` và `(2,2,5,5)`, nên chọn hộp chỉ số 1.
