# Bài CV4.2 – Nhãn mặt nạ và đánh giá phân đoạn

> **CV4 · 2 buổi** · Buổi 1 kiểm tra nhãn trước và sau biến đổi. Buổi 2 tính metric và phân tích lớp hiếm.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Đọc ID mặt nạ và đổi kích thước mà vẫn giữ nhãn.
- Tính Dice và mIoU từ ma trận nhầm lẫn.
- Loại pixel ignore đúng chỗ và báo số pixel của lớp hiếm.

## Ôn nhanh kiến thức cần có

CV1.5 giới thiệu đổi kích thước. CV3.1 tính IoU. CV4.1 đưa ra logits và nhãn ID từng pixel.

## Mở đầu

Đố nhanh. Mặt nạ có ID 0 là nền và ID 2 là vết nứt. Nếu phép resize sinh ra giá trị 1 ở giữa, pixel ấy thuộc lớp nào? Trong bảng nhãn của bạn, lớp 1 vốn dành cho vết bẩn.

## Trực giác

Hãy hình dung mỗi pixel đeo một bảng tên. Khi thu nhỏ bản đồ, bạn có thể lấy bảng tên của vị trí gần nhất. Pha hai tên với nhau sẽ tạo thẻ mới dù không có ai mang tên đó.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Nearest neighbor | Láng giềng gần nhất | Lấy nguyên giá trị tại vị trí gần nhất. | Pixel đầu ra sao chép ID 2. |
| Ignore label | Nhãn bỏ qua | Đánh dấu pixel ngoài phạm vi chấm hoặc học. | Vùng biên có ID 255. |
| Support | Số mẫu chuẩn | Số pixel chuẩn hợp lệ của lớp. | Vết nứt có 12 pixel. |
| Dice score | Hệ số Dice | Lấy hai lần phần trùng chia cho tổng hai diện tích. | Hai mask trùng hẳn có Dice 1. |
| Mean IoU | IoU trung bình theo lớp | Trung bình IoU của các lớp đủ điều kiện. | Nền 0,9 và vật 0,5 cho 0,7. |

### Chuẩn bị mặt nạ

Ảnh và nhãn phải trải qua cùng phép crop, lật và biến đổi tọa độ. Nội suy song tuyến tính phù hợp với cường độ ảnh. Dùng láng giềng gần nhất cho ID. Với PNG dùng bảng màu, đọc chỉ số gốc bằng Pillow ở mode P. Với màu RGB thật, lập bảng ánh xạ từng bộ màu sang ID. Kiểm tra tập ID và nhìn ảnh chồng mặt nạ để phát hiện lệch lưới.

### Đếm theo lớp

TP là số pixel lớp đang xét được chấm đúng. FP là pixel lớp khác bị gán vào lớp đó. FN là pixel chuẩn của lớp bị gán sai. IoU = TP / (TP + FP + FN). Dice = 2TP / (2TP + FP + FN). Các số đếm có đơn vị pixel. Tỷ lệ nằm trong [0, 1]. Với TP = 2, FP = 1 và FN = 1, IoU = 2/4 = 0,5 và Dice = 4/6 ≈ 0,667. Pixel ignore được bỏ theo nhãn chuẩn trước khi đếm cả TP, FP và FN.

Bài này cộng ma trận trên toàn tập rồi tính từng lớp. mIoU lấy trung bình đều các lớp có hợp khác 0, gồm nền. Nếu lớp vắng ở cả hai phía, bỏ khỏi trung bình và ghi rõ. Nếu vắng ở nhãn nhưng có dự đoán, hợp dương và IoU bằng 0. Công bố cả IoU theo lớp và số pixel chuẩn. Chẳng hạn luôn đoán nền trên 99 pixel nền và 1 pixel lỗi có accuracy 99%, IoU lỗi 0 và mIoU (0,99 + 0)/2 = 0,495. Có thể lấy thêm ảnh chứa lớp hiếm từ tập train hoặc dùng trọng số loss tính trên train. Giữ nguyên phân bố tập test.

## Thực hành Colab

### Ô 1 – Kiểm chứng ID khi resize

Dùng Pillow. Mặt nạ tự tạo dạng 1 × 2, bên trái là nền và bên phải là lỗi.

```python
from PIL import Image

mask = Image.new("L", (2, 1))
mask.putdata([0, 2])
for method in (Image.Resampling.NEAREST, Image.Resampling.BILINEAR):
    resized = mask.resize((6, 1), resample=method)
    print(method.name, sorted(set(resized.tobytes())))
```

```text
NEAREST [0, 2]
BILINEAR [0, 1, 2]
```

### Ô 2 – Đếm và tính metric

Chạy độc lập. Nhãn và dự đoán dạng danh sách phẳng có cùng chiều dài. Hàng là nhãn chuẩn, cột là dự đoán.

```python
def confusion(target, prediction, num_classes, ignore=255):
    table = [[0] * num_classes for _ in range(num_classes)]
    for truth, pred in zip(target, prediction, strict=True):
        if truth == ignore:
            continue
        if not (0 <= truth < num_classes and 0 <= pred < num_classes):
            raise ValueError("ID ngoài bảng nhãn")
        table[truth][pred] += 1
    return table


def class_scores(table):
    scores = []
    for c, row in enumerate(table):
        tp = row[c]
        support = sum(row)
        predicted = sum(r[c] for r in table)
        union = support + predicted - tp
        iou = tp / union if union else None
        dice = 2 * tp / (support + predicted) if union else None
        scores.append((support, iou, dice))
    return scores
```

### Ô 3 – Kiểm tra pixel ignore và lớp hiếm

Chạy sau ô 2. Dự đoán pixel ignore là lớp 1 nhưng phép chấm sẽ bỏ pixel đó. Lớp 2 vắng cả hai phía.

```python
truth = [0, 0, 0, 1, 1, 1, 255]
pred = [0, 0, 1, 1, 1, 0, 1]
table = confusion(truth, pred, 3)
scores = class_scores(table)
valid = [iou for _, iou, _ in scores if iou is not None]
print(table)
print(scores)
print(f"mIoU = {sum(valid) / len(valid):.3f}")
```

```text
[[2, 1, 0], [1, 2, 0], [0, 0, 0]]
[(3, 0.5, 0.6666666666666666), (3, 0.5, 0.6666666666666666), (0, None, None)]
mIoU = 0.500
```

## Lỗi thường gặp

- Lưu mask qua JPEG sinh thêm giá trị do nén. Kiểm tra các ID từ tệp đọc lại và dùng PNG.
- Loại sai pixel dựa trên dự đoán. Tạo vùng hợp lệ từ nhãn chuẩn.
- Tính trung bình IoU từng ảnh rồi gọi là mIoU gộp toàn tập. Công bố cách gộp và số mẫu theo lớp.

## Ứng dụng thực tế

- Đo lớp phủ đất khi lớp ao nhỏ hơn nhiều so với lớp đất.
- Kiểm tra vết nứt trên bề mặt có nhiều vùng nền.

## Tóm tắt

- Giữ ID rời rạc khi resize.
- Loại vùng ignore trước khi đếm.
- Ghi chính sách lớp vắng và báo support cạnh Dice, IoU.

```text
Ảnh và nhãn → cùng lưới → lọc ignore → ma trận → Dice, IoU theo lớp
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Nội suy nào giữ ID?

- A. Nearest
- B. Bilinear
- C. Bicubic
- D. Trung bình

**Câu 2.** Ignore lấy từ đâu?

- A. Logits
- B. Nhãn chuẩn
- C. Dự đoán
- D. Thứ tự ảnh

**Câu 3.** Support lớp là gì?

- A. Số ảnh
- B. Số pixel dự đoán lớp đó
- C. Số pixel chuẩn của lớp
- D. Số kênh ảnh

**Câu 4.** Hàng chuẩn, cột dự đoán. TP lớp 1 nằm ở đâu?

- A. Hàng 0 cột 1
- B. Hàng 1 cột 0
- C. Tổng hàng 1
- D. Hàng 1 cột 1

### Vận dụng

**Câu 5.** TP = 2, FP = 1, FN = 1. IoU?

- A. 1/3
- B. 1/2
- C. 2/3
- D. 1

**Câu 6.** Cùng số đếm trên, Dice?

- A. 1/2
- B. 1/3
- C. 2/3
- D. 1

**Câu 7.** Một lớp không có trong nhãn, có dự đoán 4 pixel. IoU?

- A. 0
- B. 1
- C. None
- D. 4

**Câu 8.** Hai lớp có IoU 0,2 và 0,8. mIoU?

- A. 0,2
- B. 0,8
- C. 1
- D. 0,5

### Phân tích

**Câu 9.** Ảnh có 99 nền, 1 lỗi. Đoán toàn nền. Kết quả nào đúng?

- A. IoU lỗi 0
- B. Recall lỗi 1
- C. mIoU 0,99
- D. Dice lỗi 1

**Câu 10.** Mask có ID hợp lệ nhưng ảnh chồng lệch 5 pixel. Kiểm tra gì trước?

- A. Đổi seed
- B. Đồng bộ crop và tọa độ
- C. Tăng trọng số lớp
- D. Đổi tên lớp

## Bài tập thực hành

### Bài 1 – Cơ bản

Thay dự đoán ở pixel ignore và kiểm tra bảng giữ nguyên.

```python
changed = pred.copy()
# TODO: thay phần tử cuối của changed và so hai ma trận
```

### Bài 2 – Trung bình

Trên 10 trimap Oxford-IIIT Pet, báo số pixel vật, nền và biên trước/sau resize. Dùng bài CV4.1 để tải. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

```python
from collections import Counter

before, after = Counter(), Counter()
for index in range(10):
    _, mask = pets[index]
    # TODO: cập nhật bộ đếm trước và sau nearest resize
    pass
```

### Bài 3 – Thử thách

Thiết kế báo cáo cho lớp có dưới 1% pixel. Tiêu chí là có support, xử lý lớp vắng và giải thích được ít nhất một trường hợp accuracy cao nhưng IoU lớp hiếm thấp.

```python
num_classes = 2

def build_report(target, prediction):
    # TODO: tạo ma trận và trả bảng có support và IoU theo lớp
    raise NotImplementedError
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Nên resize nhãn thế nào? | Dùng láng giềng gần nhất. |
| IoU chia cho gì? | Số pixel thuộc hợp. |
| Dice nhân gì với 2? | Số pixel giao. |
| Ignore có tính vào FP không? | Bỏ pixel đó trước khi chấm. |
| Lớp vắng cả hai phía xử lý ra sao? | Ghi không xác định và bỏ khỏi mIoU theo quy ước bài. |

## Đọc thêm và câu hỏi chuyển bài

Hai vật liền nhau có cùng ID lớp. Cần đổi kiểu đầu ra nào để tách được từng chiếc ở [CV4.3](bai_cv4.03_instance_panoptic_segmentation.md)?

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Nearest sao chép ID. Ba cách còn lại trộn số và có thể sinh ID khác.
2. **B**. Nhãn quyết định vùng chấm. Các nguồn còn lại không định nghĩa giá trị chuẩn.
3. **C**. Support đếm số pixel chuẩn. B là kích thước dự đoán, A và D khác đơn vị.
4. **D**. Ô chéo là trùng lớp. A là FP, B là FN, C là support.
5. **B**. Hợp có 4 pixel. 1/3 dùng sai mẫu, 2/3 là Dice và 1 đòi khớp hoàn toàn.
6. **C**. Dice là 4/6. A là IoU, B thiếu hệ số hai, D vượt kết quả thật.
7. **A**. Giao bằng 0 và hợp bằng 4. B đòi trùng, C dùng với hợp 0, D là số đếm.
8. **D**. Trung bình đều là 0,5. A và B chỉ lấy một lớp, C là tổng.
9. **A**. TP lỗi bằng 0 và FN bằng 1. Recall và Dice lỗi đều 0, mIoU là 0,495.
10. **B**. Lệch hình học thường do transform không đồng bộ. Ba lựa chọn kia không hiệu chỉnh vị trí.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Hai bảng giống nhau vì pixel bị loại trước khi đếm.

```python
assert confusion(truth, pred[:-1] + [2], 3) == table
```

#### Bài 2 – Trung bình

Dùng Counter cho pixel. So tỷ phần thay vì so trực tiếp số đếm giữa hai độ phân giải.

```python
from collections import Counter
before, after = Counter(), Counter()
for index in range(10):
    _, mask = pets[index]
    before.update(mask.getdata())
    after.update(mask.resize((64, 64), Image.Resampling.NEAREST).getdata())
for counts in (before, after):
    print({c: n / sum(counts.values()) for c, n in sorted(counts.items())})
```

#### Bài 3 – Thử thách

Đưa hai hàng nền và lỗi, ghi số TP/FP/FN cùng Dice, IoU. Đưa ví dụ 99 nền và 1 lỗi vào bảng. Cộng ma trận toàn tập trước khi tính và đánh dấu None khi hợp bằng 0.
