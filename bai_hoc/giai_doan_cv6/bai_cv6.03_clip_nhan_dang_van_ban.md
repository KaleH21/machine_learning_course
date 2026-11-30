# Bài CV6.3 – CLIP và nhận dạng theo văn bản

> **CV6 · 2 buổi** · Buổi 1 xếp ảnh theo cosine. Buổi 2 dùng CLIP thật cho tìm ảnh, zero-shot và so hai prompt.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Chuẩn hóa embedding để so ảnh và chữ bằng cosine.
- Tìm ảnh theo câu truy vấn và phân loại zero-shot bằng tên lớp.
- Đo thay đổi dự đoán khi viết prompt khác và đọc giới hạn của điểm.

## Ôn nhanh kiến thức cần có

CV6.2 dùng cặp đối sánh, CV6.1 mã hóa ảnh, CV2.9 phân biệt điểm mô hình với độ tin cậy.

## Mở đầu

Khách gõ “a round orange fruit”. Kho ảnh chỉ có vài từ khóa ngắn và nhiều ảnh chưa được gắn nhãn chi tiết. Bạn muốn tìm ảnh gần nghĩa và dùng cùng mô hình để chọn giữa các loại trái cây.

## Trực giác

Hai người mô tả cùng một bức ảnh bằng hình và bằng chữ. CLIP học cách đặt hai mô tả hợp nhau gần nhau trên cùng bản đồ. Khi tìm ảnh, câu truy vấn trở thành một điểm để tra các ảnh lân cận.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Dual encoder | Hai bộ mã hóa | Nhánh ảnh và nhánh chữ cho vectơ trong không gian chung. | Mã hóa kho ảnh một lần. |
| Cosine similarity | Độ tương đồng cosine | Đo mức hai vectơ cùng hướng. | Vectơ giống hướng có cosine 1. |
| Zero-shot classification | Phân loại không học thêm nhãn đích | So ảnh với mô tả các lớp ứng viên. | So “a photo of an apple” và “a photo of an orange”. |
| Prompt template | Khuôn lời nhắc | Cách lồng tên lớp vào câu. | “a close-up photo of a {label}”. |

### Từ huấn luyện sang sử dụng

CLIP học chọn đúng cặp ảnh–chữ trong batch theo cả hai chiều. Khi đã chuẩn hóa độ dài L2, cosine là tích vô hướng: $s=a\cdot b/(\|a\|\|b\|)$. a,b là embedding không đơn vị. Ví dụ a=(3,4), b=(0,2), tích 8 và chuẩn lần lượt 5,2 cho s=0,8. Vector bằng 0 không có cosine xác định. Khi tìm ảnh, xếp toàn kho theo cosine của mỗi ảnh với một câu. Khi phân loại zero-shot, giữ ảnh và xếp các mô tả lớp. Có thể gộp embedding của nhiều khuôn sau chuẩn hóa rồi chuẩn hóa lần nữa. [Bài báo CLIP](https://arxiv.org/abs/2103.00020) · [Mã và checkpoint CLIP](https://github.com/openai/CLIP)

### Đọc điểm và khảo sát lời nhắc

Nếu softmax trên các lớp ứng viên, tổng bằng 1 trong tập đó. Thêm lớp cạnh tranh có thể làm thay đổi giá trị softmax. Cosine và xếp hạng tự thân chưa nói rằng mô hình nhận dạng đúng ngoài tập lựa chọn. Giữ nguyên ảnh và tên lớp, rồi chỉ đổi khuôn để đo độ nhạy. Thử từng nhóm truy vấn như màu sắc, thuộc tính, ngôn ngữ và quan hệ. Tiền xử lý gốc dùng center crop, nên vật ở rìa cũng có thể bị cắt.

## Thực hành Colab

### Ô 1 – Tính cosine và xếp kho mô phỏng

Python chuẩn. Ba vectơ tự đặt để kiểm hợp đồng tính điểm, chưa có mô hình ảnh.

```python
from math import sqrt


def cosine(a, b):
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        raise ValueError("Cosine cần vectơ khác 0")
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


gallery = {"a": (3, 4), "b": (0, 2), "c": (-2, 0)}
query = (0, 2)
ranking = sorted(gallery,
                 key=lambda name: (-cosine(gallery[name], query), name))
print(ranking, round(cosine(gallery["a"], query), 3))
```

```text
['b', 'a', 'c'] 0.8
```

### Ô 2 – Cài gói CLIP chính thức

Chạy trong Colab có PyTorch và TorchVision. Nếu chỉ làm ô 1 thì có thể bỏ qua. Checkpoint ViT-B/32 được tải ở ô sau.

```python
%pip install -q git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
```

### Ô 3 – Mã hóa bốn ảnh thật

Sau ô 2. Dùng ảnh mẫu OpenCV, tải theo tên. Dùng đúng preprocess của checkpoint. ViT-B/32 trả embedding 512 chiều. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
from io import BytesIO
from urllib.request import urlopen

import clip
import torch
from PIL import Image
from torch.nn import functional as F

base = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
names = ["apple.jpg", "orange.jpg", "baboon.jpg", "butterfly.jpg"]


def load_photo(name):
    with urlopen(base + name, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()
photos = [load_photo(name) for name in names]
with torch.inference_mode():
    batch = torch.stack([preprocess(photo) for photo in photos]).to(device)
    image_z = F.normalize(model.encode_image(batch).float())

print(tuple(image_z.shape))
```

```text
(4, 512)
```

### Ô 4 – Truy vấn và đổi khuôn prompt

Chạy sau ô 3. So top 3 cho một câu truy vấn. Tiếp theo giữ bốn lớp cố định và so số ảnh đổi dự đoán giữa hai khuôn.

```python
def encode_text(texts):
    with torch.inference_mode():
        tokens = clip.tokenize(texts).to(device)
        return F.normalize(model.encode_text(tokens).float())


text_z = encode_text(["a round orange fruit"])
scores = (text_z @ image_z.T)[0]
top = sorted(range(len(names)), key=lambda i: (-float(scores[i]), names[i]))
print([names[i] for i in top[:3]])

labels = ["apple", "orange", "baboon", "butterfly"]
templates = ["{}", "a photo of a {}"]
decisions = []
cosines = []
for template in templates:
    embeddings = encode_text([template.format(label) for label in labels])
    values = image_z @ embeddings.T
    cosines.append(values)
    preds = values.argmax(dim=1).tolist()
    decisions.append(preds)
    print(template, [labels[index] for index in preds])
print("số ảnh đổi lớp", sum(a != b for a, b in zip(*decisions)))
delta = float((cosines[1] - cosines[0]).abs().max())
print("chênh cosine lớn nhất", round(delta, 3))
```

Trong lần chạy CPU, truy vấn trả orange.jpg, apple.jpg và baboon.jpg theo thứ tự. Hai khuôn đều dự đoán đúng bốn lớp trong ảnh mẫu. Chênh lệch cosine lớn nhất giữa hai khuôn là 0,052, dù lớp đứng đầu giữ nguyên.

## Lỗi thường gặp

- Dùng điểm chấm của vectơ chưa chuẩn hóa. Chuẩn hóa từng hàng ảnh và từng hàng chữ trước khi nhân.
- Tạo template khác đồng thời đổi lớp hoặc tiền xử lý. Giữ các yếu tố kia để biết thay đổi đến từ đâu.
- Dùng CLIP toàn ảnh như mô hình trả tọa độ vật. Dùng mô hình grounding ở CV6.4 khi cần hộp.

## Ứng dụng thực tế

- Tìm ảnh mẫu trong thư viện truyền thông bằng câu mô tả.
- Gợi ý nhãn ban đầu cho ảnh hàng hóa thuộc danh sách lớp đã định.

## Tóm tắt

- CLIP đặt ảnh và chữ vào không gian chung.
- Tìm ảnh xếp cột ảnh, zero-shot xếp cột lớp.
- Prompt, ngôn ngữ và tập lớp ảnh hưởng kết quả.

```text
Ảnh → encoder ảnh ─┐
Chữ → encoder chữ ─┴→ chuẩn hóa → cosine → xếp hạng
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** CLIP dùng bao nhiêu nhánh mã hóa trong bài?

- A. Hai
- B. Một
- C. Ba
- D. Không có

**Câu 2.** Cosine cần gì?

- A. Tên ảnh
- B. Hai vectơ khác 0
- C. Nhãn train mới
- D. Mô tả có dấu chấm

**Câu 3.** Zero-shot dùng gì để đại diện lớp?

- A. Vectơ toàn 0
- B. Tên file ảnh
- C. Câu mô tả lớp
- D. Kích thước ảnh

**Câu 4.** Trong truy xuất văn bản sang ảnh, ta xếp gì?

- A. Chỉ tên lớp
- B. Câu hỏi
- C. Bbox
- D. Các ảnh kho

### Vận dụng

**Câu 5.** Cosine giữa (3,4) và (0,2) là?

- A. 0,8
- B. 8
- C. 0,4
- D. 1

**Câu 6.** Nếu a và b đã chuẩn hóa, cosine bằng gì?

- A. Tổng chuẩn
- B. Tích vô hướng
- C. Khoảng cách theo pixel
- D. Hiệu chuẩn mô hình

**Câu 7.** Có 5 truy vấn, 8 ảnh. Shape ma trận chữ @ ảnh.T?

- A. [8,5]
- B. [5,5]
- C. [5,8]
- D. [13]

**Câu 8.** Muốn đo riêng tác động prompt, làm gì?

- A. Đổi ảnh và prompt
- B. Đổi cả checkpoint
- C. Đổi tên lớp và ảnh
- D. Giữ ảnh, lớp và checkpoint, đổi khuôn

### Phân tích

**Câu 9.** Softmax lớp táo cao trong hai lớp táo/cam. Có thể kết luận gì?

- A. Táo xếp cao trong các lựa chọn đó
- B. Xác suất đúng ở mọi miền
- C. Ảnh chắc chắn không có vật khác
- D. Bbox đã được xác định

**Câu 10.** Ảnh có vật nhỏ ở sát mép và thường bị bỏ. Kiểm tra gì?

- A. Thời gian lưu file
- B. Crop của tiền xử lý và vùng ảnh thực vào encoder
- C. Seed của trình soạn
- D. Tên biến embedding

## Bài tập thực hành

### Bài 1 – Cơ bản

Tìm ảnh trong gallery ô 1 với query mới (3,4). Kiểm tra ảnh đầu tiên.

```python
new_query = (3, 4)
# TODO: xếp lại theo cosine
```

### Bài 2 – Trung bình

Dùng bốn ảnh thật ở ô 3. Thêm truy vấn mô tả không trùng nguyên tên tệp và ghi vị trí ảnh mong đợi, kể cả ca mô tả mơ hồ. [Ảnh mẫu OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data)

```python
queries = ['an insect with patterned wings', 'a primate face']
# TODO: tính cosine và in tên theo từng truy vấn
```

### Bài 3 – Thử thách

So tiếng Anh và tiếng Việt trên cùng bộ truy vấn, có nhóm diễn đạt màu và số lượng. Tiêu chí gồm ít nhất 10 cặp câu, nhãn liên quan độc lập và một phân tích hạng thay đổi.

```python
paired_queries = []
# TODO: lập cặp câu cùng nghĩa và chấm theo cùng ảnh chuẩn
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| CLIP mã hóa loại dữ liệu nào? | Ảnh và chữ. |
| Cosine khi đã chuẩn hóa? | Tích vô hướng. |
| Zero-shot cần chuẩn bị gì? | Danh sách lớp và mô tả lớp. |
| Prompt sensitivity là gì? | Kết quả đổi khi đổi cách diễn đạt. |
| CLIP toàn ảnh có hộp không? | Cần một mô hình định vị riêng. |

## Đọc thêm và câu hỏi chuyển bài

Nếu người dùng hỏi “quả ở bên trái” và yêu cầu khoanh vùng, đầu ra cần thêm gì? [Mô hình thị giác–ngôn ngữ và grounding](bai_cv6.04_mo_hinh_thi_giac_ngon_ngu_grounding.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Có encoder ảnh và chữ. B thiếu một nhánh, C và D sai kiến trúc.
2. **B**. Mẫu số là tích hai chuẩn. A, C, D không định nghĩa cosine.
3. **C**. Câu đi qua encoder chữ. A, B, D không mã hóa lớp theo cách này.
4. **D**. Kho ảnh là tập ứng viên. A, B, C khác đầu ra.
5. **A**. 8/(5×2)=0,8. B chưa chia, C dùng sai mẫu, D đòi cùng hướng.
6. **B**. Hai chuẩn bằng 1. A, C, D không tương đương.
7. **C**. Hàng theo truy vấn và cột theo ảnh. A đảo, B thiếu, D cộng số hàng.
8. **D**. D cô lập thay đổi. Ba cách kia thêm yếu tố nhiễu.
9. **A**. Điểm tương đối phụ thuộc tập lớp. B và C vượt dữ liệu, D cần đầu định vị.
10. **B**. Center crop có thể bỏ vật. A, C, D không cho biết pixel đã vào mẫu.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Ảnh a có cosine 1 và đứng đầu.

```python
ranked = sorted(gallery, key=lambda key: -cosine(gallery[key], new_query))
assert ranked[0] == "a"
```

#### Bài 2 – Trung bình

Hai đích chủ quan tương ứng butterfly.jpg và baboon.jpg. Cần đọc thứ hạng thật và kiểm tra ảnh nào bị nhầm.

```python
values = encode_text(queries) @ image_z.T
for query, row in zip(queries, values):
    order = sorted(range(len(names)), key=lambda i: (-float(row[i]), names[i]))
    print(query, [names[i] for i in order])
```

#### Bài 3 – Thử thách

Viết bản dịch trước khi chạy. Báo hit@1 và vị trí đúng cho từng cặp. Xem riêng câu đếm và câu có từ đồng nghĩa khi giải thích lỗi.
