# Bài CV2.2 – Kiến trúc CNN kinh điển: LeNet và VGG

> **CV2 · 1 buổi** · Đọc kiến trúc theo từng lớp, dựng một mạng kiểu LeNet và kiểm tra thiết kế khối VGG.

## Sau bài này bạn có thể

- Lần theo kích thước ảnh qua các lớp kiểu LeNet để chọn đúng đầu phân loại.
- Giải thích cách VGG lặp lại tích chập 3 × 3 và gộp theo từng khối.
- Tính số trọng số khi dùng một nhân lớn hoặc nhiều nhân nhỏ.
- Chạy một bước huấn luyện và phân biệt kiểm tra kỹ thuật với đánh giá mô hình.

## Ôn nhanh

1 buổi. Lần shape của LeNet, so một khối VGG và xác nhận trọng số thay đổi qua một lần cập nhật.

CV2.1 đã giải thích Conv2d, pooling và vùng cảm nhận. Bài 3.5 giới thiệu loss, optimizer và bài 3.9 đã huấn luyện PyTorch.

## Tình huống thực tế

Bạn cần nhận dạng chữ số cho máy đọc tem có tài nguyên hạn chế. Một đồng nghiệp đưa hai sơ đồ mạng. Hãy kiểm tra lớp nào tốn nhiều bộ nhớ trọng số và đầu phân loại nhận bao nhiêu giá trị trước khi chọn.

## Trực giác

Một CNN phân loại thường có phần đọc ảnh và phần ra quyết định. Các lớp đầu giữ lưới tương đối lớn để thấy nét. Các khối sau giảm lưới và tăng số kênh để biểu diễn nhiều mẫu. Cách lặp các khối cho biết mô hình đặt phần lớn tính toán ở đâu.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Backbone | Thân trích xuất đặc trưng | Các lớp tích chập và gộp trước vector phân loại. |
| Classifier head | Đầu phân loại | Lớp tuyến tính biến vector thành 10 điểm cho chữ số. |
| Logit | Điểm lớp thô | Với điểm [2, −1, 0], chỉ số lớn nhất là 0. |
| Flatten | Trải phẳng | 16 mặt phẳng 5 × 5 thành vector 400 phần tử. |
| Stage | Chặng mạng | Một nhóm tích chập cùng kích thước trước lớp gộp. |

### LeNet-5 và phiên bản dùng trong bài

LeNet-5 được thiết kế để đọc chữ số. Các lớp C1 và C3 được xen với lớp lấy mẫu xuống S2 và S4. Mô hình lịch sử dùng phép lấy mẫu xuống có tham số, kết nối kênh chọn lọc ở C3 và đầu ra kiểu RBF (hàm cơ sở xuyên tâm). Sau S4, C5 của LeNet-5 dùng 120 nhân 5 × 5 trên mặt phẳng 5 × 5, tạo 120 đáp ứng 1 × 1. Tiếp theo F6 có 84 đơn vị. Một Linear từ 400 đến 120 có vai trò tính toán tương đương C5 khi cố định kích thước ở 5 × 5 và mọi kênh được kết nối. Mã thực hành giữ ý tưởng kích thước và nhịp tích chập → gộp, dùng các thành phần PyTorch quen thuộc như ReLU, AvgPool2d và 10 logits. [Bài báo LeNet-5](https://doi.org/10.1109/5.726791)

| Bước trong phiên bản thực hành | Shape một mẫu C × H × W |
|---|---|
| Đầu vào xám | 1 × 32 × 32 |
| Conv 5 × 5, 6 kênh, đệm 0 | 6 × 28 × 28 |
| AvgPool 2 × 2, stride 2 | 6 × 14 × 14 |
| Conv 5 × 5, 16 kênh, đệm 0 | 16 × 10 × 10 |
| AvgPool 2 × 2, stride 2 | 16 × 5 × 5 |

Lớp tuyến tính đầu nhận `16×5×5=400` số mỗi ảnh. Nếu dùng ảnh 28 × 28 trực tiếp thì các chiều không gian đi qua `28 → 24 → 12 → 8 → 4`. Flatten chỉ có `16×4×4=256` số, nên cần đổi cách chuẩn bị ảnh hoặc đổi đầu phân loại. Một lớp tuyến tính có `i×o+o` tham số khi có bias, `i` và `o` là số chiều vào và ra. Ví dụ `400×120+120=48.120` tham số, lớn hơn hai lớp tích chập đầu cộng lại.

### VGG dùng khối nhỏ lặp lại

VGG-16 có 13 lớp tích chập và 3 lớp fully connected (kết nối đầy đủ). Năm chặng có số lớp tích chập lần lượt là 2, 2, 3, 3, 3. Các lớp 3 × 3, stride 1, padding 1 giữ kích thước. MaxPool 2 × 2 ở cuối từng chặng giảm một nửa khi cạnh chẵn. Chẳng hạn đầu vào 224 đi qua các cạnh `224 → 112 → 56 → 28 → 14 → 7`, với số kênh lần lượt 64, 128, 256, 512, 512 sau mỗi chặng. Đầu nối từ `512×7×7=25.088` số tới 4.096 số có hơn 102 triệu trọng số, cho thấy chi phí lớn của phần dense trong kiến trúc gốc. [Bài báo VGG](https://arxiv.org/abs/1409.1556)

Hai lớp 3 × 3 liên tiếp, stride 1, cho vùng cảm nhận 5 × 5 tại vị trí trong ảnh. Khi mỗi lớp có 16 kênh vào và ra, bỏ bias để dễ so, hai lớp nhỏ có `2×16×16×9=4.608` trọng số, một lớp 5 × 5 có `16×16×25=6.400`. Giữa hai lớp nhỏ có thêm ReLU nên có thể biểu diễn hàm khác. Chi phí chạy còn phụ thuộc số vị trí, kích thước tensor trung gian và phần cứng.

### Điểm lớp và loss

Với 10 chữ số, mỗi ảnh có 10 logits. `CrossEntropyLoss` nhận logits `(N,10)` và nhãn nguyên `(N,)`. Khi dự đoán một nhãn, lấy `argmax(dim=1)`, tức vị trí điểm lớn nhất. Ví dụ `[0,3,1]` cho nhãn 1. Khi chỉ muốn chọn nhãn lớn nhất, có thể lấy trực tiếp từ logits.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các ô mẫu chạy trên CPU. Chạy lại từ đầu để đặt lại seed.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Chuẩn bị thư viện

Ô đầu tiên. Seed 22 phục vụ khởi tạo và chia dữ liệu. Dùng CPU.

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np

torch.manual_seed(22)
torch.set_num_threads(2)
```

### Ô 2 – Dựng mạng kiểu LeNet và lần shape

Sau Ô 1. Đầu vào giả có hai ảnh 32 × 32. Kết quả gồm kích thước từng khối và số tham số.

```python
class LeNetStyle(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(1, 6, 5), nn.ReLU(),
                                   nn.AvgPool2d(2))
        self.second = nn.Sequential(nn.Conv2d(6, 16, 5), nn.ReLU(),
                                    nn.AvgPool2d(2))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(400, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10)
        )

    def forward(self, x):
        return self.head(self.second(self.first(x)))

net = LeNetStyle()
dummy = torch.zeros(2, 1, 32, 32)
with torch.no_grad():
    a = net.first(dummy)
    b = net.second(a)
    scores = net.head(b)
print("Shape:", [tuple(t.shape) for t in (a, b, scores)])
print("Tham số:", sum(p.numel() for p in net.parameters()))
```

```text
Shape: [(2, 6, 14, 14), (2, 16, 5, 5), (2, 10)]
Tham số: 61706
```

### Ô 3 – So một khối kiểu VGG với nhân lớn

Sau Ô 1. Dữ liệu tự tạo có 16 kênh. Giữ kích thước 14 × 14 qua tích chập và giảm còn 7 × 7 sau gộp.

```python
block = nn.Sequential(
    nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.ReLU(),
    nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.ReLU(),
    nn.MaxPool2d(2)
)
wide = nn.Conv2d(16, 16, 5, padding=2, bias=False)
with torch.no_grad():
    out = block(torch.zeros(1, 16, 14, 14))
print("Khối:", tuple(out.shape), sum(p.numel() for p in block.parameters()))
print("Nhân 5 × 5:", wide.weight.numel())
```

```text
Khối: (1, 16, 7, 7) 4608
Nhân 5 × 5: 6400
```

### Ô 4 – Chạy một bước trên ảnh thật

Sau Ô 2. Chia Digits theo nhãn, phóng từ 8 × 8 lên 32 × 32 cho đầu vào LeNet. Chọn một batch từ train. Loss là kết quả bước thử và có thể dao động nhỏ theo phiên bản. [Nguồn ảnh Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
digits = load_digits()
x = torch.tensor(digits.images, dtype=torch.float32)[:, None] / 16
# Nội suy giữ nguyên số kênh. Kích thước đích khớp đầu phân loại.
x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
y = torch.tensor(digits.target, dtype=torch.long)
train_idx, val_idx = train_test_split(
    np.arange(len(y)), test_size=0.2, stratify=digits.target, random_state=22
)
opt = torch.optim.SGD(net.parameters(), lr=0.05)
batch = train_idx[:32]
opt.zero_grad()
logits = net(x[batch])
loss = F.cross_entropy(logits, y[batch])
loss.backward()
opt.step()
print(tuple(logits.shape), y.dtype)
print("Loss bước đầu:", round(loss.item(), 3))
```

```text
(32, 10) torch.int64
Loss bước đầu: 2.284
```

### Ô 5 – Kiểm tra một bước cập nhật có tác dụng

Sau Ô 4. Lặp phép đo trên chính batch huấn luyện để kiểm tra luồng gradient. Dùng cùng một tham số trước và sau bước cập nhật. Đại lượng cuối là độ lệch tuyệt đối lớn nhất của trọng số đó.

```python
weight = next(net.parameters())
before = weight.detach().clone()
opt.zero_grad()
step_loss = F.cross_entropy(net(x[batch]), y[batch])
step_loss.backward()
gradient_norm = weight.grad.norm().item()
opt.step()
step_delta = (weight.detach() - before).abs().max().item()
print(f"Chuẩn gradient {gradient_norm:.6f}")
print(f"Thay đổi lớn nhất {step_delta:.6f}")
assert gradient_norm > 0 and step_delta > 0
```

Hai số dương với batch mẫu. Giá trị phụ thuộc khởi tạo và phiên bản PyTorch.

```text
Chuẩn gradient 0.011142
Thay đổi lớn nhất 0.000130
```

**Tự kiểm tra.** Giải thích cần thêm tập validation để kết luận mô hình học được cách phân loại ảnh mới.

## Phân tích kết quả và lỗi

Phiên bản kiểu LeNet có 61.706 tham số. Hai khối tích chập chỉ chiếm 2.572 tham số. Phần còn lại nằm ở head, trong đó lớp 400 → 120 chiếm riêng 48.120. So sánh này chỉ đếm số giá trị học. Lớp tích chập vẫn tính lại tại nhiều vị trí, vì vậy đếm tham số và đo thời gian trả lời hai câu hỏi khác nhau.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Lỗi nhân ma trận ở Linear | In shape sau khối gộp, lấy C × H × W rồi khớp in_features. |
| Loss báo sai kiểu nhãn | Dùng nhãn chỉ số dạng long, giữ trục batch. |
| Loss học chậm sau khi thêm softmax | Đưa logits trực tiếp vào CrossEntropyLoss. |
| Bộ nhớ tăng mạnh ở đầu phân loại | Đếm in_features × out_features. Thử gộp trước khi nối dense. |

## Ứng dụng thực tế

- Tự động đọc ký tự in dùng CNN nhỏ để giữ chi phí thấp.
- Tìm ảnh theo nội dung có thể tái sử dụng vector trích từ thân CNN.
- Kiểm tra sản xuất ưu tiên shape và số tham số phù hợp với thiết bị tại chỗ.

## Tóm tắt

1. LeNet xen tích chập với giảm kích thước.
2. VGG tổ chức tầng theo khối 3 × 3 lặp lại.
3. Trải phẳng cần biết số phần tử thực tế.
4. Đếm tham số từng lớp để tìm điểm tốn bộ nhớ.
5. Một bước cập nhật chỉ xác minh luồng tính.

```text
Ảnh → các khối tích chập/gộp → vector → logits → loss
       theo dõi C, H, W       tính số đầu vào của Linear
```

## Trắc nghiệm

### Nhớ và hiểu

1. Flatten làm gì? **A.** Tạo nhãn · **B.** Đổi điểm âm · **C.** Trải các chiều đặc trưng thành vector · **D.** Sinh kernel
2. VGG-16 dùng nhân chính kích thước nào? **A.** 1 × 1 · **B.** 3 × 3 · **C.** 5 × 5 · **D.** 7 × 7
3. Head phân loại 10 chữ số thường trả gì? **A.** Một số loss cho từng pixel · **B.** Một hộp · **C.** 10 logits mỗi ảnh · **D.** 10 ảnh
4. Hai tích chập 3 × 3 stride 1 nối nhau có vùng cảm nhận lý thuyết bao nhiêu? **A.** 3 × 3 · **B.** 4 × 4 · **C.** 5 × 5 · **D.** 6 × 6

### Vận dụng

5. 6 × 14 × 14 qua Conv5, đệm 0, 16 kênh ra thành gì? **A.** (16,10,10) · **B.** (6,10,10) · **C.** (16,14,14) · **D.** (16,7,7)
6. 16 × 5 × 5 trải phẳng có bao nhiêu số? **A.** 80 · **B.** 256 · **C.** 400 · **D.** 512
7. Linear(8,10) có bias cần bao nhiêu tham số? **A.** 18 · **B.** 80 · **C.** 90 · **D.** 100
8. Logits [0,3,1] ứng với nhãn chỉ số nào? **A.** 0 · **B.** 1 · **C.** 2 · **D.** 3

### Phân tích

9. Đổi đầu vào LeNet từ 32 về 28 mà giữ head. Dấu hiệu nào dễ gặp? **A.** Head nhận 256 số thay vì 400 · **B.** Số nhãn tự đổi thành 28 · **C.** SGD tự đổi learning rate · **D.** Số ảnh trong batch tăng
10. Loss hữu hạn sau một bước chứng minh điều gì? **A.** Mô hình chính xác 100% · **B.** Không còn overfitting · **C.** Luồng tính chạy trên batch thử · **D.** Đã đo được năng lực trên ảnh mới

## Bài tập thực hành

### Bài 1 · Tính ngược in_features

Sau Ô 2. Dùng đầu vào 28 × 28, đi qua hai khối, chưa gọi head. In shape và số phần tử cần cho Linear.

```python
# TODO: Đo shape sau khối thứ hai và trải phẳng từ trục 1.
```

### Bài 2 · Kiểm tra dự đoán trên validation Digits

Sau Ô 4. Chạy mô hình ở chế độ đánh giá trên 64 chỉ số đầu của validation. Báo số khớp và giải thích ý nghĩa hạn chế sau một batch huấn luyện.

```python
# TODO: Dùng eval, inference_mode, argmax và đếm khớp.
```

### Bài 3 · Giảm tham số đầu phân loại

Sau Ô 2. Thiết kế đầu dùng global average pooling. Báo shape 10 logits và số tham số cũ, mới. Giải thích đánh đổi khi gộp vị trí.

```python
# TODO: Tạo head mới, chạy với b và so số tham số.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| LeNet hướng tới dữ liệu nào? | Ảnh chữ số. |
| VGG dùng kernel chính cỡ nào? | 3 × 3. |
| Hai lớp 3 × 3 cho vùng cảm nhận? | 5 × 5 với stride 1. |
| Vì sao kiểm tra shape trước Linear? | Số đặc trưng phải khớp in_features. |
| CrossEntropyLoss nhận gì? | Logits và nhãn nguyên. |

## Đọc thêm và chuẩn bị bài sau

Nếu xếp sâu hơn mà tối ưu lại khó, ta có thể thêm một đường đi tắt cho thông tin không? CV2.3 bắt đầu với câu hỏi đó.

## Đáp án và lời giải

### Trắc nghiệm

1. **C** — Flatten đổi shape, giữ giá trị. A, B, D là thao tác khác.
2. **B** — Các lớp tích chập trong VGG-16 dùng 3 × 3. A, C, D là kích thước khác.
3. **C** — Mỗi lớp có một điểm. A là phép đánh giá, B là định vị, D nhầm điểm với ảnh.
4. **C** — Lớp sau mở rộng hai ô mỗi trục. A bỏ lớp sau, B chỉ thêm một, D đếm trùng.
5. **A** — 14−5+1=10 và có 16 kênh ra. B giữ nhầm C, C giữ nhầm kích thước, D áp gộp không có.
6. **C** — 16×25=400. A chỉ nhân một chiều, B thuộc đầu vào 28, D dùng kích thước khác.
7. **C** — 80 trọng số cộng 10 bias. A cộng hai chiều, B thiếu bias, D giả định 10 đầu vào.
8. **B** — Điểm lớn nhất 3 ở chỉ số 1. A và C có điểm thấp hơn, D là giá trị điểm.
9. **A** — Mặt phẳng cuối còn 4 × 4. B, C, D độc lập với kích cỡ ảnh.
10. **C** — Bước thử xác minh shape và cập nhật. A, B, D cần kết quả đánh giá riêng.

### Bài 1 · Tính ngược in_features

Giá trị cần là 256 phần tử trên một ảnh.

```python
with torch.no_grad():
    z = net.second(net.first(torch.zeros(1, 1, 28, 28)))
print(tuple(z.shape), z.flatten(1).shape[1])
```

### Bài 2 · Kiểm tra dự đoán trên validation Digits

Kết quả chỉ là phép kiểm tra dự đoán trên một lát dữ liệu.

```python
check = val_idx[:64]
net.eval()
with torch.inference_mode():
    predicted = net(x[check]).argmax(dim=1)
print(int((predicted == y[check]).sum()), "/", len(check))
```

### Bài 3 · Giảm tham số đầu phân loại

Pool cho 16 số một ảnh. Lớp 16 → 10 chỉ có 170 tham số.

```python
head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                     nn.Linear(16, 10))
print(tuple(head(b).shape))
print(sum(p.numel() for p in net.head.parameters()),
      sum(p.numel() for p in head.parameters()))
```
