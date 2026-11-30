# Bài CV6.7 – Thích nghi mô hình với miền đích

> **CV6 · 2 buổi** · Buổi 1 thiết kế split theo nguồn. Buổi 2 so few-shot với adapter và chấm nhóm miền mới.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tách dữ liệu nguồn, nhãn hỗ trợ và các nhóm test độc lập.
- So few-shot prototype với tinh chỉnh một adapter nhỏ.
- Đọc độ chính xác theo nhóm và phát hiện đánh đổi khi đổi miền.

## Ôn nhanh kiến thức cần có

CV2.5 thảo luận transfer learning. CV6.2 chấm encoder cố định. CV6.3 dùng zero-shot. Ôn chia tập ở 1.11.

## Mở đầu

Một bộ nhận dạng chữ số đã học từ ảnh chữ nằm giữa. Camera mới làm chữ lệch sang phải. Bạn chỉ có năm nhãn mỗi lớp để thích nghi và muốn biết mô hình còn dùng được với chữ bị lệch nhiều hơn hay không.

## Trực giác

Chuyển sang một máy ảnh mới giống chuyển sang đọc chữ viết từ một cây bút khác. Có thể học một vài mẫu chuẩn để nhận ra nét quen. Cũng có thể chỉnh nhẹ cách đọc mà vẫn giữ kiến thức cũ.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Domain shift | Thay đổi miền | Đầu vào hoặc quan hệ nhãn đổi giữa nguồn và đích. | Ký tự trong ảnh bị lệch vị trí. |
| Few-shot | Học với ít mẫu | Dùng vài ví dụ có nhãn cho mỗi lớp. | 5 mẫu mỗi chữ số. |
| Prototype | Vectơ đại diện lớp | Trung bình đặc trưng các mẫu hỗ trợ của một lớp. | Trung bình hai vectơ cho chữ 8. |
| Adapter | Mô-đun thích nghi nhỏ | Thành phần tham số nhỏ được huấn luyện thêm. | Nén 32 xuống 4 chiều rồi đưa trở lại. |
| Support set | Tập hỗ trợ | Mẫu có nhãn được phép dùng để thích nghi. | 50 ảnh cho 10 lớp. |

### Hai cách thích nghi

Cách prototype giữ encoder cố định, lấy trung bình vectơ đã mã hóa trong từng lớp và tìm vectơ đại diện gần nhất. Với hai mẫu lớp A có embedding (1,1) và (3,1), trung bình là (2,1). Query (2,2) cách A 1 đơn vị đặc trưng. Nếu prototype lớp B là (5,2), khoảng cách tới B là 3 và hệ chọn A. Khoảng cách ở đây đo trong không gian đặc trưng, không có đơn vị pixel.

Adapter học biến đổi nhỏ phía sau encoder. Với đặc trưng 32 chiều, một cặp lớp tuyến tính không bias 32 → 4 → 32 có $32\times4+4\times32=256$ tham số. Dùng cộng dư và khởi tạo lớp sau bằng 0 để ban đầu giữ nguyên biểu diễn. Bài này huấn luyện adapter và đầu phân lớp hiện có, giữ encoder gốc cố định. Việc thêm tham số khiến mô hình có thể fit tập ít nhãn mạnh hơn, đồng thời dễ quá khớp nếu chọn cấu hình từ test.

### Giao thức

Bài dùng Digits thật và mô phỏng camera mới bằng phép dịch ngang, điền phần thiếu bằng 0. Chia theo ảnh gốc trước khi tạo biến thể. Source fit trên ảnh sạch. Support 5 ảnh mỗi lớp chỉ lấy từ phần giữ riêng, dịch một pixel. Test dùng các ảnh gốc còn lại và ba nhóm biến thể: sạch, dịch 1, dịch 2. Dịch 2 là điều kiện không xuất hiện trong support. So theo nhóm và giữ mẫu số. Vì các nhóm test dùng chung ảnh gốc, đọc chênh lệch theo cặp. Dữ liệu mô phỏng một yếu tố dịch, khác với việc kiểm chứng trên camera thật. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

## Thực hành Colab

### Ô 1 – Tính prototype bằng tay

Python chuẩn. Hai điểm của lớp A và hai điểm của lớp B nằm trong mặt phẳng đặc trưng mô phỏng.

```python
from math import dist
from statistics import mean

groups = {"A": [(1, 1), (3, 1)], "B": [(4, 2), (6, 2)]}
centers = {label: tuple(map(mean, zip(*vectors)))
           for label, vectors in groups.items()}
query = (2, 2)
print(centers, min(centers, key=lambda label: dist(query, centers[label])))
```

```text
{'A': (2, 1), 'B': (5, 2)} A
```

### Ô 2 – Tạo các miền từ split theo ảnh gốc

Dùng PyTorch và scikit-learn. Seed 67. Split phân tầng, giữ riêng support/test trước khi dịch ảnh.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(67)
torch.set_num_threads(1)
digits = load_digits()
x = torch.tensor(digits.images / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
source, target = train_test_split(range(len(y)), test_size=0.45,
                                   stratify=y, random_state=67)
pool, test = train_test_split(target, test_size=0.75, stratify=y[target],
                             random_state=68)
support = [idx for label in range(10)
           for idx in [i for i in pool if y[i] == label][:5]]


def shifted(images, dx):
    if dx == 0:
        return images.flatten(1)
    moved = torch.zeros_like(images)
    moved[:, :, dx:] = images[:, :, :-dx]
    return moved.flatten(1)


assert not (set(source) & set(test) or set(pool) & set(test))
print(len(source), len(support), len(test))
```

```text
988 50 607
```

### Ô 3 – Fit mô hình nguồn

Sau ô 2. Encoder là MLP nhỏ. Adapter khởi tạo cho hiệu chỉnh bằng 0 và giữ cố định lúc học nguồn.

```python
class DigitsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 96), nn.ReLU(),
                                     nn.Linear(96, 32), nn.ReLU())
        self.adapter = nn.Sequential(nn.Linear(32, 4, bias=False), nn.ReLU(),
                                     nn.Linear(4, 32, bias=False))
        nn.init.zeros_(self.adapter[-1].weight)
        self.head = nn.Linear(32, 10)

    def forward(self, image):
        z = self.encoder(image)
        return self.head(z + self.adapter(z))


def train_model(model, data, labels, epochs, lr):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    criterion = nn.CrossEntropyLoss()
    rng = torch.Generator().manual_seed(69)
    for _ in range(epochs):
        for idx in torch.randperm(len(data), generator=rng).split(64):
            optimizer.zero_grad()
            loss = criterion(model(data[idx]), labels[idx])
            loss.backward()
            optimizer.step()
    return model.eval()


base = DigitsModel()
base.adapter.requires_grad_(False)
train_model(base, shifted(x[source], 0), y[source], 12, 0.005)
print(sum(p.numel() for p in base.adapter.parameters()))
```

```text
256
```

### Ô 4 – Dùng 5 nhãn mỗi lớp và chấm theo nhóm

Sau ô 3. Hai phương pháp thích nghi dùng đúng tập support giống nhau. Điều kiện d=2 chỉ xuất hiện khi chấm. Số cụ thể phụ thuộc phiên bản thư viện.

```python
from copy import deepcopy

support_x = shifted(x[support], 1)
support_y = y[support]
with torch.no_grad():
    z = base.encoder(support_x)
    prototypes = torch.stack([z[support_y == label].mean(0)
                              for label in range(10)])

adapted = deepcopy(base)
adapted.encoder.requires_grad_(False)
adapted.adapter.requires_grad_(True)
train_model(adapted, support_x, support_y, 15, 0.003)

with torch.inference_mode():
    for offset in (0, 1, 2):
        test_x = shifted(x[test], offset)
        nearest = torch.cdist(base.encoder(test_x), prototypes).argmin(1)
        predictions = (base(test_x).argmax(1), nearest,
                       adapted(test_x).argmax(1))
        accuracy = [round(float((pred == y[test]).float().mean()), 3)
                    for pred in predictions]
        print(offset, len(test), accuracy)
```

```text
0 607 [0.957, 0.567, 0.801]
1 607 [0.474, 0.717, 0.583]
2 607 [0.143, 0.194, 0.13]
```

Ba cột trong ngoặc lần lượt là mô hình nguồn, prototype và adapter. Với dịch 1 pixel, prototype đạt 0,717 so với 0,474 của mô hình nguồn. Ở nhóm ảnh sạch, mô hình nguồn cao nhất. Cả ba xuống thấp khi dịch 2 pixel, đặc biệt vì thao tác dịch có thể làm mất một phần nét ở rìa.

## Lỗi thường gặp

- Chia sau khi sinh biến thể nên cùng ảnh gốc vào support và test. Chia theo ID gốc trước.
- Dùng kết quả nhóm dịch 2 để lựa chọn adapter rồi vẫn báo đó là miền chưa thấy. Dùng validation riêng.
- Báo một điểm chung che đánh đổi giữa miền sạch và mới. Đọc accuracy từng nhóm kèm số ảnh.

## Ứng dụng thực tế

- Thích nghi kiểm tra linh kiện khi thay thiết bị chụp.
- Chuyển bộ nhận dạng ảnh tài liệu sang máy quét có điều kiện mới.

## Tóm tắt

- Dùng ít nhãn cùng budget cho mọi phương pháp.
- Tách theo gốc để tránh rò rỉ giữa các biến thể.
- So nguồn, đích đã tiếp xúc và miền chưa thấy theo nhóm.

```text
Nguồn có nhãn → encoder gốc
Support đích → prototype hoặc adapter → test theo nhóm độc lập
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Domain shift là gì?

- A. Miền dữ liệu thay đổi
- B. Một lớp tuyến tính
- C. Chỉ mất file
- D. Một ngưỡng IoU

**Câu 2.** Prototype lớp trong bài tính thế nào?

- A. Giá trị lớn nhất toàn ảnh
- B. Trung bình các embedding hỗ trợ cùng lớp
- C. Tổng timestamp
- D. Màu gốc

**Câu 3.** Adapter mục đích gì?

- A. Xóa dataset
- B. Tạo test
- C. Chỉnh biểu diễn với ít tham số
- D. Đếm ảnh

**Câu 4.** Support set dùng ở đâu?

- A. Chỉ ghi log
- B. Sau khi đã đo test để sửa điểm
- C. Chỉ làm ảnh minh họa
- D. Thích nghi ở miền đích

### Vận dụng

**Câu 5.** 5 ảnh mỗi lớp, 10 lớp. Số ảnh support?

- A. 50
- B. 15
- C. 5
- D. 10

**Câu 6.** Hai embedding (1,1) và (3,1) cho prototype nào?

- A. (4,2)
- B. (2,1)
- C. (1,3)
- D. (0,0)

**Câu 7.** Adapter 32→4→32 không bias có bao nhiêu trọng số?

- A. 32
- B. 128
- C. 256
- D. 1024

**Câu 8.** Muốn giữ miền d=2 chưa thấy, được dùng nó ở đâu?

- A. Fit prototype
- B. Chọn epoch
- C. Chọn strength
- D. Chấm cuối

### Phân tích

**Câu 9.** Dịch ảnh gốc rồi chia theo ảnh biến thể có nguy cơ gì?

- A. Cùng ảnh gốc lọt hai tập
- B. Giảm cỡ tệp
- C. Không có nhãn nào
- D. Tăng số lớp tự động

**Câu 10.** Adapter tăng điểm đích nhưng giảm miền sạch. Báo thế nào?

- A. Chỉ báo điểm đích
- B. Ghi cả hai điểm và mô tả đánh đổi
- C. Lấy điểm tốt nhất làm chung
- D. Bỏ miền sạch ngay

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi query thành (4,2) trong ô 1. So khoảng cách tới hai prototype.

```python
new_query = (4, 2)
# TODO: tìm lớp gần nhất
```

### Bài 2 – Trung bình

Chạy trên Digits thật của ô 2 với 1 và 5 mẫu mỗi lớp. Tính prototype và chấm d=0,1,2. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
budgets = (1, 5)
# TODO: lấy support theo budget, tạo prototype và chấm cùng test
```

### Bài 3 – Thử thách

Dùng một dịch chuyển khác như làm mờ hoặc giảm tương phản. Tiêu chí gồm miền validation độc lập, budget bằng nhau và kết quả theo nhóm độ biến đổi.

```python
conditions = []
# TODO: xây nhóm theo điều kiện ảnh và chốt test trước khi thử
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Few-shot cần bao nhiêu nhãn? | Một số nhỏ đã chốt theo lớp. |
| Prototype là gì? | Trung bình embedding theo lớp. |
| Adapter giữ phần nào cố định trong bài? | Encoder gốc. |
| Chia trước hay sau biến đổi? | Trước, theo ảnh gốc. |
| Miền giữ lại dùng lúc nào? | Sau khi chốt cấu hình. |

## Đọc thêm và câu hỏi chuyển bài

Khi xây dịch vụ tìm ảnh, cách so embedding với tìm từ khóa trên cùng dữ liệu là gì? [Project CV-6 · Tìm ảnh bằng mô tả](bai_cv6.08_project_tim_anh_bang_mo_ta.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Domain shift nói về khác biệt nguồn và đích. B, C, D khác khái niệm.
2. **B**. Lấy centroid của lớp. A, C, D không cho đại diện đặc trưng này.
3. **C**. Adapter học phần thay đổi nhỏ. A, B, D khác tác vụ.
4. **D**. Support có nhãn cho bước thích nghi. A và C bỏ công dụng, B gây rò rỉ.
5. **A**. 5×10=50. B cộng, C và D chỉ một chiều.
6. **B**. Lấy trung bình từng cột. A là tổng, C đảo số, D không đúng.
7. **C**. Mỗi chiều nối 128, hai lớp là 256. A thiếu chiều, B đếm một lớp, D lấy bình phương.
8. **D**. Chỉ chấm cuối tránh dùng thông tin test. A, B, C đều ảnh hưởng mô hình.
9. **A**. Biến thể cùng nguồn có thể trùng thông tin. B, C, D không phải hệ quả chính.
10. **B**. Hai điểm giúp đánh giá phạm vi dùng. A, C, D làm mất thông tin.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Cách A √5 và cách B 1, chọn B.

```python
assert min(centers, key=lambda key: dist(new_query, centers[key])) == "B"
```

#### Bài 2 – Trung bình

Mỗi lớp thứ tự support cố định, lựa chọn 1 nằm trong lựa chọn 5. Dùng base.encoder và công thức torch.cdist ở ô 4. Báo chênh accuracy và số mẫu mỗi nhóm.

#### Bài 3 – Thử thách

Giữ khung chia theo gốc và thêm mức biến đổi chưa thấy. Có thể chạy nhiều seed lấy support và báo độ lệch chuẩn theo seed. Kiểm tra xem tăng điểm đích có đi kèm suy giảm ở ảnh sạch.
