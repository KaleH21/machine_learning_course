# Bài CV4.7 – Project CV-4 · Phân đoạn để đo vùng vật thể

> **CV4 · 3 buổi** · Buổi 1 chốt dữ liệu và baseline. Buổi 2 huấn luyện đối chứng. Buổi 3 chấm test, xem ca lỗi và nộp báo cáo.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Thiết lập phép so giữa ngưỡng ảnh và mô hình phân đoạn học từ nhãn.
- Chốt tham số trên train/validation và giữ test theo lô riêng.
- Báo Dice, IoU, sai số diện tích và truy lại ảnh có lỗi.
- Nộp notebook tái lập và quyết định phương pháp theo tiêu chí đã chốt.

## Ôn nhanh kiến thức cần có

CV1.2 giới thiệu threshold. CV4.1 tạo đầu ra theo pixel. CV4.2 định nghĩa Dice và IoU. CV4.6 đo diện tích và sai số biên.

## Mở đầu

Một dây chuyền muốn đo vùng lớp phủ màu đỏ trên tấm mẫu. Ca trước dùng ngưỡng độ sáng. Khi ca mới đổi đèn, nền có chỗ sáng hơn lớp phủ. Chủ quy trình muốn biết dùng cách cũ hay một bộ phân đoạn học từ màu ảnh, với điều kiện ưu tiên đo đúng diện tích.

## Trực giác

Hãy hình dung hai người kiểm hàng. Người đầu nhìn ô nào sáng hơn ngưỡng thì đánh dấu. Người thứ hai được học từ các ô màu đã gán nhãn. Cả hai phải thử trên cùng các lô mới và người kiểm định giữ riêng đáp án của các lô đó.

## Phần 1 – Chốt đề bài và tiêu chí nghiệm thu

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Baseline | Đường cơ sở | Phương pháp đơn giản dùng để đối chứng. | Pixel sáng hơn một ngưỡng trở thành vùng phủ. |
| Pixel classifier | Bộ phân lớp pixel | Mô hình gán lớp cho mỗi pixel theo đặc trưng. | Hồi quy logistic học từ màu RGB. |
| Group split | Chia tập theo lô | Giữ tất cả ảnh một lô ở cùng một tập. | Lô 6 chỉ có trong test. |
| Area MAE | Sai số tuyệt đối trung bình diện tích | Trung bình chênh lệch diện tích không dấu trên ảnh. | Hai ảnh sai 3 và 7 pixel cho MAE 5 pixel. |
| Signed area error | Sai số diện tích có dấu | Diện tích dự đoán trừ diện tích chuẩn. | Sai số −8 cho thấy thiếu 8 pixel. |

**Yêu cầu bàn giao.** Nộp một notebook chạy từ đầu, bảng split ghi lô và số ảnh, bảng tham số thử trên validation, bảng test chung và theo điều kiện chiếu sáng, ba ảnh lỗi có nhãn chồng và nhận xét. Lưu từng dòng kết quả test với ID ảnh. Đầu ra dùng để đo tổng vùng lớp phủ 2D trong ảnh 48 × 36. Ảnh thực hành được mô phỏng để người học chạy nhanh và có nhãn chính xác. Một quyết định triển khai cần thêm các lô thật được gán nhãn độc lập.

## Phần 2 – Khóa giao thức

Dữ liệu do notebook sinh với seed 47. Có 8 lô, mỗi lô 4 ảnh. Lô 0–3 dùng train, lô 4–5 dùng validation và lô 6–7 dùng test. Mỗi lô có hiệu ứng ánh sáng dùng chung. Lô chẵn và lẻ đại diện hai hướng tương phản khác nhau. Một số pixel mép có hòa màu, mô phỏng vùng biên khó đo. Mô hình học trọng số trên train, giữ ngưỡng xác suất 0,5. Baseline chọn ngưỡng sáng trên validation. Khi đã chốt cấu hình, chạy một lượt test cho cả hai.

Dice và IoU được tính cho lớp vật rồi lấy trung bình theo ảnh, mỗi ảnh có trọng số bằng nhau. Nếu hai mask đều rỗng, ghi rõ và loại ảnh đó khỏi trung bình Dice/IoU. Với ảnh có vật chuẩn hoặc dự đoán, giữ ảnh trong phép tính. Area MAE lấy trên toàn bộ ảnh, gồm cả ảnh rỗng nếu mở rộng dữ liệu. Với chuẩn có 20 pixel, dự đoán 18 và phần giao 15, Dice = 2 × 15/(20 + 18) ≈ 0,789 và IoU = 15/(20 + 18 − 15) ≈ 0,652. Sai số diện tích có dấu là −2 pixel, sai số tuyệt đối là 2 pixel. Hai mặt nạ bằng diện tích nhưng lệch vị trí có sai số diện tích bằng 0 dù IoU thấp. Vì thế cần cả hai nhóm số đo.

**Tiêu chí lựa chọn mô phỏng.** Chọn phương pháp có Area MAE thấp nhất trong số các phương pháp có Dice trung bình đạt ít nhất 0,80. Nếu cả hai không đạt, ghi không đạt tiêu chí và xem ba ca xấu nhất để xác định bước kiểm tra tiếp theo. Ngưỡng này dùng cho bài học. Khi chuyển sang dây chuyền thật, chốt ngưỡng bằng yêu cầu sai số của quy trình.

## Phần 3 – Thực hành Colab

### Bước 1 – Tạo ảnh và chia theo lô

Chạy bằng Python chuẩn, không cần tải dữ liệu. Mỗi pixel lưu ba kênh RGB nguyên 0–255. Nhãn là ID 0 hoặc 1. Một vòng vành mỏng có màu pha. Bảng cuối in số ảnh mỗi tập.

```python
from random import Random

WIDTH, HEIGHT = 48, 36
rng = Random(47)


def make_sample(batch, index, illumination):
    cx, cy = rng.randint(14, 33), rng.randint(12, 23)
    rx, ry = rng.randint(6, 12), rng.randint(5, 9)
    object_brighter = batch % 2 == 1
    image, mask = [], []
    for y in range(HEIGHT):
        for x in range(WIDTH):
            ring = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            inside = ring <= 1
            # Cả hai nhóm có nền và vật với độ sáng tương phản khác nhau.
            base = illumination + (24 if inside == object_brighter else -24)
            tint = 21 if inside else -21
            if 0.8 <= ring <= 1.2:
                tint //= 3
            channels = (base + tint, base, base - tint)
            image.append(tuple(v + rng.randint(-14, 14) for v in channels))
            mask.append(inside)
    return f"{batch}-{index}", image, mask


batches = {}
for batch in range(8):
    light = rng.randint(82, 172)
    batches[batch] = [make_sample(batch, i, light) for i in range(4)]

train = [sample for b in range(4) for sample in batches[b]]
valid = batches[4] + batches[5]
test = batches[6] + batches[7]
print(len(train), len(valid), len(test))
```

```text
16 8 8
```

### Bước 2 – Chọn baseline trên validation

Chạy sau bước 1. Đo Dice, IoU và sai số diện tích bằng cùng hàm cho hai phương pháp. Chọn ngưỡng theo Dice, với cùng điểm thì ưu tiên ngưỡng nhỏ hơn.

```python
from statistics import mean


def score(truth, prediction):
    overlap = sum(a and b for a, b in zip(truth, prediction, strict=True))
    actual, estimated = sum(truth), sum(prediction)
    total = actual + estimated
    if not total:
        return None, None, 0
    return 2 * overlap / total, overlap / (total - overlap), estimated - actual


def threshold_mask(image, threshold):
    # Chuyển RGB sang mức sáng luma, thang 0 đến 255.
    return [0.299 * r + 0.587 * g + 0.114 * b >= threshold
            for r, g, b in image]


def validation_dice(threshold):
    values = [score(mask, threshold_mask(image, threshold))[0]
              for _, image, mask in valid]
    return mean(value for value in values if value is not None)


grid = range(40, 221, 10)
baseline_threshold = max(grid, key=validation_dice)
print(baseline_threshold, round(validation_dice(baseline_threshold), 3))
```

```text
110 0.609
```

### Bước 3 – Học bộ phân đoạn pixel

Chạy sau bước 1. Dùng [hồi quy logistic ở bài 2.4](../giai_doan_2/bai_2.04_logistic_regression.md), áp dụng cùng bộ trọng số lên từng pixel. Đặc trưng x là (R − B)/255 để đo sắc đỏ tương đối. x không có đơn vị và nằm trong [−1, 1]. Điểm z = w × x + b, với w là trọng số và b là độ lệch. Nếu w = 10, x = 0,2 và b = −1 thì z = 1, xác suất sigmoid là 1/(1 + exp(−1)) ≈ 0,731. Mỗi lượt dùng gradient từ toàn bộ pixel train. Chốt số lượt và ngưỡng quyết định trước test.

```python
from math import exp


def feature(pixel):
    red, _, blue = pixel
    return (red - blue) / 255


examples = [(feature(pixel), y) for _, image, mask in train
            for pixel, y in zip(image, mask, strict=True)]
weight, bias = 0.0, 0.0
for _ in range(150):
    dw, db = 0.0, 0.0
    for x, y in examples:
        probability = 1 / (1 + exp(-(weight * x + bias)))
        error = probability - y
        dw += error * x
        db += error
    # Gradient trung bình của logistic loss trên pixel train.
    weight -= 8 * dw / len(examples)
    bias -= 8 * db / len(examples)


def learned_mask(image):
    # Logit >= 0 tương đương xác suất >= 0,5.
    return [weight * feature(pixel) + bias >= 0 for pixel in image]


print(round(weight, 3), round(bias, 3))
```

```text
16.714 -1.049
```

### Bước 4 – Chấm tập test và lưu CSV

Chạy sau bước 2 và 3. Báo điểm chung và hai lô test. Cột sai số có dấu giúp phát hiện xu hướng đo thừa hoặc thiếu. Đơn vị diện tích là số pixel. Tệp CSV là kết quả mẫu có thể lưu cùng notebook.

```python
import csv

methods = {
    "nguong": lambda image: threshold_mask(image, baseline_threshold),
    "logistic": learned_mask,
}
rows = []
for name, predict in methods.items():
    for sample_id, image, truth in test:
        dice, iou, error = score(truth, predict(image))
        rows.append(dict(method=name, sample=sample_id, dice=dice,
                         iou=iou, area_error=error))


def report(items):
    values = [item for item in items if item["dice"] is not None]
    dice = mean(item["dice"] for item in values) if values else None
    iou = mean(item["iou"] for item in values) if values else None
    return dict(n=len(items), dice=dice, iou=iou,
                mae=mean(abs(item["area_error"]) for item in items),
                bias=mean(item["area_error"] for item in items))


reports = {name: report([r for r in rows if r["method"] == name])
           for name in methods}
for name, overall in reports.items():
    items = [row for row in rows if row["method"] == name]
    print(name, "test", {k: round(v, 3) if v is not None else None
                         for k, v in overall.items()})
    groups = sorted({r["sample"].split("-", 1)[0] for r in items
                     if "-" in r["sample"]})
    for group in groups:
        scores = report([r for r in items
                         if r["sample"].startswith(group + "-")])
        print(name, group, {k: round(v, 3) if v is not None else None
                            for k, v in scores.items()})

qualified = [name for name, value in reports.items()
             if value["dice"] is not None and value["dice"] >= 0.80]
decision = min(qualified, key=lambda name: reports[name]["mae"],
               default="không đạt")
print("lựa chọn", decision)

with open("ket_qua_cv4.csv", "w", newline="", encoding="utf-8") as file:
    output = csv.DictWriter(file, fieldnames=list(rows[0]))
    output.writeheader()
    output.writerows(rows)
```

Kết quả mẫu trên 8 ảnh test với seed 47. Cột sai số có dấu âm cho thấy logistic có xu hướng đo thiếu. Mô hình đạt ngưỡng Dice 0,80 và được chọn trong phép thử mô phỏng.

| Phương pháp | Dice | IoU | MAE (pixel) | Sai số có dấu (pixel) |
|---|---|---|---|---|
| Ngưỡng ảnh | 0,232 | 0,133 | 1.276,375 | +1.276,375 |
| Logistic | 0,940 | 0,886 | 23,625 | −23,625 |

### Bước 5 – Xem ca lỗi diện tích của từng phương pháp

Chạy sau bước 4 trên Colab. Lấy tối đa ba ca có sai số diện tích tuyệt đối lớn nhất của mỗi phương pháp. Cột 1 là RGB, cột 2 là nhãn, cột 3 là dự đoán. Ảnh cuối tô đỏ vùng đo thừa và xanh lam vùng bỏ sót. Các ảnh được phóng theo nearest để đọc từng pixel.

```python
from IPython.display import display
from PIL import Image

by_id = {sample_id: (image, mask) for sample_id, image, mask in test}
worst = []
for name in methods:
    candidates = [row for row in rows if row["method"] == name]
    candidates.sort(key=lambda row: abs(row["area_error"]), reverse=True)
    worst.extend(candidates[:3])
for row in worst:
    pixels, truth = by_id[row["sample"]]
    pred = methods[row["method"]](pixels)
    raw = Image.new("RGB", (WIDTH, HEIGHT))
    raw.putdata(pixels)
    target = Image.new("L", raw.size)
    target.putdata([255 * v for v in truth])
    proposal = Image.new("L", raw.size)
    proposal.putdata([255 * v for v in pred])
    overlay = raw.copy()
    for index, (a, b) in enumerate(zip(truth, pred, strict=True)):
        if a != b:
            color = (70, 140, 255) if a else (255, 70, 70)
            overlay.putpixel((index % WIDTH, index // WIDTH), color)
    panel = Image.new("RGB", (WIDTH * 4, HEIGHT))
    for index, view in enumerate((raw, target, proposal, overlay)):
        panel.paste(view, (index * WIDTH, 0))
    print(row["sample"], row["method"], row["area_error"])
    display(panel.resize((WIDTH * 8, HEIGHT * 2), Image.Resampling.NEAREST))
```

## Lỗi thường gặp

- Chọn ngưỡng sau khi đọc kết quả lô test. Chỉ chọn trên validation rồi giữ nguyên cấu hình.
- Chia ngẫu nhiên từng pixel giữa train và test. Giữ toàn bộ ảnh cùng lô trong một tập.
- Chỉ báo diện tích hoặc IoU. Kiểm tra cả sai số đo và vị trí, rồi xem ảnh lỗi.

## Ứng dụng thực tế

- Đo vùng sơn phủ trên mẫu sản xuất.
- Đo vùng đổi màu của nông sản dưới đèn được kiểm soát.

## Tóm tắt

- So hai phương pháp trên cùng test theo lô.
- Giữ cấu hình sau validation.
- Đọc Dice, IoU, sai số diện tích và ảnh lỗi để ra quyết định.

```text
Lô ảnh → train, validation, test → ngưỡng và logistic → cùng bộ chấm
                                                     ↓
                                           CSV → ảnh lỗi → quyết định
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Baseline dùng tín hiệu gì?

- A. Độ sáng
- B. Tên lô
- C. Nhãn test
- D. Tọa độ hộp

**Câu 2.** Đơn vị Area MAE ở bài?

- A. mm
- B. Pixel diện tích
- C. Phần trăm
- D. Giây

**Câu 3.** Chọn ngưỡng biết nhãn ở tập nào?

- A. Test
- B. Mọi tập
- C. Validation
- D. Chỉ ảnh chưa nhãn

**Câu 4.** Bộ logistic trả gì trên mỗi pixel?

- A. Một hộp
- B. Một ID đoạn phim
- C. Tọa độ
- D. Một điểm lớp vật

### Vận dụng

**Câu 5.** Mask chuẩn 20, dự đoán 18, giao 15. Hợp bằng bao nhiêu?

- A. 23
- B. 38
- C. 15
- D. 17

**Câu 6.** Sai số diện tích có dấu ở ca đó?

- A. 2
- B. −2
- C. 18
- D. 20

**Câu 7.** Hai ảnh có sai số −4 và +6. Area MAE?

- A. 1
- B. 2
- C. 5
- D. 10

**Câu 8.** z = 0, đầu ra logistic theo ngưỡng của bài?

- A. Nền
- B. Bỏ qua
- C. Không xác định
- D. Vật

### Phân tích

**Câu 9.** Diện tích đúng nhưng IoU bằng 0 có thể do đâu?

- A. Hai vùng cùng diện tích nhưng không giao
- B. Sai số có dấu luôn bằng IoU
- C. Mask phải trùng
- D. Thiếu tập train chắc chắn

**Câu 10.** Một lô có bốn ảnh. Nên chia ra sao khi kiểm tra lô mới?

- A. Chia mỗi ảnh sang một tập
- B. Giữ cả lô trong một tập
- C. Chia theo hàng pixel
- D. Chỉ đưa ảnh dễ vào test

## Bài tập thực hành

### Bài 1 – Cơ bản

Tính lại ví dụ chuẩn 20 pixel, dự đoán 18 và giao 15 với score. Dùng 23 phần tử để thể hiện hợp.

```python
truth = [True] * 20 + [False] * 3
# TODO: tạo estimate có đúng 15 pixel giao rồi tính score
```

### Bài 2 – Trung bình

Chuyển pipeline sang Oxford-IIIT Pet thật như kiểm tra mở rộng. Dùng trainval cho train/validation và split test chính thức để chấm. Giữ nguyên ID trimap khi resize, loại biên và báo MAE theo đúng lưới đã chọn. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

```python
from torchvision.datasets import OxfordIIITPet

pet_trainval = OxfordIIITPet("data", target_types="segmentation", download=True)
# TODO: tạo ba tập, loại biên trimap và chạy lại cả hai nhánh
```

### Bài 3 – Thử thách

Đề xuất phương án cho dây chuyền khi ánh sáng đổi mạnh. Nộp notebook, CSV, bảng theo điều kiện và ba ảnh lỗi. Tự đánh giá theo khả năng tái lập, cách chốt ngưỡng và tính thuyết phục của quyết định.

```python
comparison = {"nguong": {}, "logistic": {}, "doi_chung_moi": {}}
# TODO: điền cấu hình, chốt tập test và chấm trên cùng dữ liệu
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Tại sao chia theo lô? | Giảm rò rỉ điều kiện thu ảnh. |
| Baseline chọn khi nào? | Trên validation, trước khi đọc test. |
| Area MAE dùng dấu không? | Lấy trị tuyệt đối trên từng ảnh. |
| Cùng diện tích có chắc cùng vị trí? | Cần kiểm tra thêm IoU hoặc Dice. |
| CSV nên có gì? | Phương pháp, ID ảnh, Dice, IoU và sai số diện tích. |

## Đọc thêm và câu hỏi chuyển bài

Để quy đổi vùng trong ảnh sang kích thước vật lý khi camera nghiêng, cần biết những tham số nào? Quay lại phần giới thiệu CV5 trong [lộ trình](../../lo_trinh.md#cv5).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Baseline dùng luma. B không phải tín hiệu ảnh, C gây rò rỉ, D không có trong quy tắc.
2. **B**. Đếm chênh số pixel vùng. A, C, D là đại lượng khác.
3. **C**. Validation dùng chọn ngưỡng. A và B làm rò rỉ test, D thiếu tín hiệu chấm.
4. **D**. Logit cho lớp vật ở từng pixel. Ba lựa chọn kia khác kiểu đầu ra.
5. **A**. Lấy 20 + 18 − 15 = 23. B đếm trùng, C là giao, D tính sai hiệu.
6. **B**. Dự đoán trừ chuẩn là −2. 2 là sai số tuyệt đối, 18 và 20 là diện tích.
7. **C**. Trung bình (4 + 6)/2 = 5. 1 là trung bình có dấu, 2 là tổng có dấu, 10 là tổng tuyệt đối.
8. **D**. Quy tắc z ≥ 0 nhận lớp vật. A dùng dấu khác, B và C không có trong luật.
9. **A**. Sai số diện tích không lấy vị trí. B và C mâu thuẫn định nghĩa, D không suy ra được.
10. **B**. Giữ nhóm cùng điều kiện trong một tập. A và C phá nhóm, D làm lệch tiêu chí đánh giá.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Kết quả gần (0,789, 0,652, −2).

```python
truth = [True] * 20 + [False] * 3
estimate = [True] * 15 + [False] * 5 + [True] * 3
print(score(truth, estimate))
```

#### Bài 2 – Trung bình

Dùng một tập con cố định nếu tài nguyên hạn chế. Với seed 47, lấy 64 ảnh train và 16 ảnh validation từ trainval, rồi lấy 32 ảnh thuộc test chính thức. Tạo cùng một mặt nạ hợp lệ cho hai phương pháp trên mỗi ảnh. Khi tính diện tích chỉ đếm pixel hợp lệ. Nếu ảnh có ID nhóm hữu ích như giống, báo thêm sai số theo nhóm cùng số mẫu.

```python
from PIL import Image
from torchvision.datasets import OxfordIIITPet

pet_trainval = OxfordIIITPet("data", target_types="segmentation", download=True)
pet_test = OxfordIIITPet("data", split="test", target_types="segmentation")


def to_sample(source, index):
    image, label = source[index]
    pixels = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    label = label.resize((64, 64), Image.Resampling.NEAREST)
    valid_pixels = [(pixel, value == 1)
                    for pixel, value in zip(pixels.getdata(), label.getdata())
                    if value != 3]
    image, mask = map(list, zip(*valid_pixels))
    return str(index), image, mask


sampler = Random(47)
indices = sampler.sample(range(len(pet_trainval)), 80)
train = [to_sample(pet_trainval, i) for i in indices[:64]]
valid = [to_sample(pet_trainval, i) for i in indices[64:]]
test = [to_sample(pet_test, i)
        for i in sampler.sample(range(len(pet_test)), 32)]
# Chạy lại bước 2–4. Bước 4 báo điểm chung khi ID chỉ gồm chỉ số ảnh.
```

#### Bài 3 – Thử thách

Có thể bổ sung U-Net CV4.1 để kiểm tra ích lợi của ngữ cảnh so với logistic từng pixel. Huấn luyện trên cùng train, dùng validation để chọn cấu hình, rồi chạy trên một lô test mới nếu tập test cũ đã được đọc để sửa mô hình. Sau cùng đối chiếu ngưỡng nghiệm thu và chỉ ra kiểu lỗi còn lại.
