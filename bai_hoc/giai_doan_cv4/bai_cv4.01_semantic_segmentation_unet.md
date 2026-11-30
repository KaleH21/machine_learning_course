# Bài CV4.1 – Semantic segmentation với U-Net

> **CV4 · 2 buổi** · Buổi 1 lần theo encoder và decoder. Buổi 2 kiểm tra tensor trung gian và học trên mặt nạ nhỏ.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Phân biệt đầu ra phân loại ảnh với đầu ra phân lớp từng pixel.
- Theo dõi kích thước qua encoder, decoder và đường nối tắt.
- Tạo logits `[N, C, H, W]` và huấn luyện với nhãn `[N, H, W]`.

## Ôn nhanh kiến thức cần có

Ôn tích chập và pooling ở CV2.1, transfer learning ở CV2.5 và đầu ra phân đoạn ở CV3.1. Xem lại vòng lặp PyTorch ở 3.9.

## Mở đầu

Xưởng cần đo vết sơn bong trên mỗi tấm kim loại. Nhãn “có bong” chỉ giúp chọn tấm cần kiểm tra. Hộp chữ nhật có thể bao cả vùng sơn còn tốt. Bạn cần một tấm bản đồ chỉ rõ từng pixel thuộc sơn tốt hay vết bong.

## Trực giác

Hãy tưởng tượng vẽ lại một khu phố từ bản đồ tổng quan và bản vẽ từng ngõ. Bản đồ tổng quan cho biết khu nào là công viên. Bản vẽ từng ngõ giúp đặt đường ranh đúng vị trí. Khi ghép hai bản ở cùng tỷ lệ, bạn vừa biết mình đang vẽ cái gì vừa biết nét bút cần đi đâu.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Semantic segmentation | Phân đoạn ngữ nghĩa | Gán lớp cho từng pixel của ảnh. | Cả hai vết bong cùng có ID lớp 1. |
| Encoder | Bộ mã hóa | Giảm độ phân giải để gom ngữ cảnh. | Lưới 16 × 16 thành 8 × 8. |
| Decoder | Bộ giải mã | Tăng độ phân giải để tạo dự đoán đúng lưới. | Lưới 8 × 8 trở về 16 × 16. |
| Skip connection | Đường nối tắt | Chuyển đặc trưng sớm sang decoder ở cùng độ phân giải. | Nối đặc trưng 8 kênh với 16 kênh thành 24 kênh. |
| Logit | Điểm số thô | Điểm mô hình gán trước khi chuyển thành xác suất. | Pixel có cặp điểm lớp nền và vết bong là −1 và 2. |

### Đọc từng nhánh của chữ U

Trong tensor [N, C, H, W], N là số ảnh, C là số kênh, H và W là số hàng và cột pixel. Bảng theo dõi một ảnh xám. Tích chập 3 × 3 với padding 1 giữ kích thước. Max pooling lấy cực đại trong mỗi ô 2 × 2 và giảm nửa mỗi chiều. Decoder dùng phép tăng kích thước lên đúng lưới của encoder, rồi nối theo kênh. Tích chập 1 × 1 ở cuối đổi số kênh thành số lớp.

| Bước | Shape |
|---|---|
| Ảnh đầu vào | [1, 1, 16, 16] |
| Encoder trước pooling | [1, 8, 16, 16] |
| Lớp đáy sau pooling | [1, 16, 8, 8] |
| Tăng kích thước | [1, 16, 16, 16] |
| Ghép với encoder | [1, 24, 16, 16] |
| Logits từng lớp | [1, 2, 16, 16] |

Đây là U-Net nhỏ với một lần hạ và tăng kích thước. U-Net gốc có nhiều mức và cắt bớt đặc trưng ở đường nối tắt vì tích chập làm giảm kích thước. [Bài báo U-Net](https://arxiv.org/abs/1505.04597)

### Từ điểm số đến lớp và loss

Chọn argmax trên trục lớp khi suy luận. Với hai logits (0, 0), softmax cho mỗi lớp xác suất 1/2 vì mỗi điểm có exp(0) = 1, tổng là 2. Nếu nhãn chuẩn là 1, cross-entropy ở pixel đó là −ln(1/2) ≈ 0,693. Xác suất và loss này không có đơn vị vật lý. Trong PyTorch, truyền logits thô và nhãn nguyên vào CrossEntropyLoss để gộp phép chuẩn hóa và log ổn định. Lớp nền có ID 0, vết bong có ID 1. [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

## Thực hành Colab

### Ô 1 – Chọn lớp bằng tay

Chạy độc lập bằng Python. Mỗi cặp gồm hai logits của cùng một pixel.

```python
pixels = [(0, 2), (3, -1), (-1, 4)]
# So điểm giữa hai lớp trong cùng một pixel.
classes = [max(range(2), key=scores.__getitem__) for scores in pixels]
print(classes)
```

```text
[1, 0, 1]
```

### Ô 2 – Xây mạng một mức

Dùng PyTorch có sẵn trên Colab. Ô này chỉ định nghĩa kiến trúc.

```python
import torch
from torch import nn
from torch.nn import functional as F


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(1, 8, 3, padding=1)
        self.bottom = nn.Conv2d(8, 16, 3, padding=1)
        self.decoder = nn.Conv2d(24, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, image, trace=False):
        skip = self.encoder(image).relu()
        low = self.bottom(F.max_pool2d(skip, 2)).relu()
        # Dùng kích thước đích để ghép được cả ảnh kích thước lẻ.
        up = F.interpolate(low, size=skip.shape[-2:], mode="nearest")
        joined = torch.cat((skip, up), dim=1)
        logits = self.head(self.decoder(joined).relu())
        if trace:
            print([tuple(x.shape) for x in (skip, low, joined, logits)])
        return logits
```

### Ô 3 – Kiểm tra shape và cập nhật trọng số

Chạy sau ô 2. Dùng một ảnh tự tạo và seed 7. Loss cụ thể có thể dao động theo môi trường. Các shape và các điều kiện in ra là kết quả dự kiến.

```python
torch.manual_seed(7)
torch.set_num_threads(1)
x = torch.zeros(1, 1, 16, 16)
x[:, :, 5:11, 7:13] = 1
target = x[:, 0].long()
model = TinyUNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
criterion = nn.CrossEntropyLoss()

initial = criterion(model(x, trace=True), target).item()
for _ in range(20):
    optimizer.zero_grad()
    loss = criterion(model(x), target)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    logits = model(x)
    print(tuple(logits.argmax(dim=1).shape))
    print(criterion(logits, target).item() < initial)
```

```text
[(1, 8, 16, 16), (1, 16, 8, 8), (1, 24, 16, 16), (1, 2, 16, 16)]
(1, 16, 16)
True
```

## Lỗi thường gặp

- Argmax theo batch làm mất trục ảnh. Dùng dim=1 và kiểm tra đầu ra [N, H, W].
- Đưa mask float một kênh vào cross-entropy kiểu ID. Dùng tensor long với shape [N, H, W].
- Thấy loss giảm trên ảnh đã học rồi báo kết quả tổng quát. Kiểm tra trên ảnh mới và chấm theo CV4.2.

## Ứng dụng thực tế

- Kiểm tra bề mặt vật liệu để định vị vùng lỗi.
- Lập bản đồ lớp phủ đất từ ảnh trên cao.

## Tóm tắt

- Encoder gom ngữ cảnh và decoder phục hồi lưới pixel.
- Đường nối tắt đưa chi tiết vị trí sang decoder.
- Huấn luyện bằng logits thô và suy luận bằng argmax theo lớp.

```text
Ảnh → encoder → lớp đáy → decoder → logits → mask
          └── đặc trưng cùng độ phân giải ──┘
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Đầu ra semantic segmentation ở cấp nào?

- A. Ảnh
- B. Pixel
- C. Video
- D. Hộp

**Câu 2.** Nhánh nào tăng độ phân giải?

- A. Decoder
- B. Encoder
- C. Loss
- D. Nhãn

**Câu 3.** Đường nối tắt chuyển gì?

- A. Seed
- B. ID ảnh
- C. Đặc trưng encoder
- D. Tốc độ học

**Câu 4.** Logit là gì?

- A. Tọa độ
- B. Nhóm train
- C. Điểm số thô
- D. Xác suất đã chuẩn hóa

### Vận dụng

**Câu 5.** Ghép 8 và 16 kênh trên cùng lưới được bao nhiêu?

- A. 2
- B. 8
- C. 16
- D. 24

**Câu 6.** Logits có shape [4, 3, 32, 32]. Shape nhãn ID là gì?

- A. [4, 32, 32]
- B. [3, 32, 32]
- C. [4, 3, 32, 32]
- D. [32, 32]

**Câu 7.** Logits một pixel là (−2, 0, 1). Lớp thắng là bao nhiêu?

- A. 0
- B. 1
- C. 2
- D. 3

**Câu 8.** Hai logits bằng 0 cho xác suất lớp 1 nào?

- A. 0
- B. 0,5
- C. 1
- D. 2

### Phân tích

**Câu 9.** Ảnh rộng 17, sau pooling rộng 8. Cách ghép an toàn?

- A. Tăng đôi luôn
- B. Đổi trục batch
- C. Bỏ đường nối tắt
- D. Tăng đến chiều rộng 17

**Câu 10.** Loss train giảm trên đúng một ảnh. Có thể kết luận gì?

- A. Mạng học được ví dụ đang chạy
- B. Mạng đã tổng quát
- C. Mạng đạt IoU hoàn hảo
- D. Không cần test

## Bài tập thực hành

### Bài 1 – Cơ bản

Chạy ô 2 rồi tạo batch hai ảnh kích thước 15 × 17. In shape nhánh thấp và logits.

```python
sample = torch.zeros(2, 1, 15, 17)
# TODO: gọi mạng với trace=True và kiểm tra shape logits
```

### Bài 2 – Trung bình

Dùng Oxford-IIIT Pet thật. Tải dữ liệu bằng torchvision, chuyển ảnh xám và resize ảnh cùng trimap về 64 × 64. Giữ ba ID rời rạc. Kiểm tra loss một lượt. Dữ liệu khoảng 800 MB. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)

```python
from torchvision.datasets import OxfordIIITPet

pets = OxfordIIITPet("data", target_types="segmentation", download=True)
image, trimap = pets[0]
# TODO: resize ảnh và trimap, đổi ID và chạy loss ba lớp
```

### Bài 3 – Thử thách

So ảnh có và không có đường nối tắt. Tự định nghĩa tập ảnh mới. Tiêu chí là hai mô hình nhận cùng dữ liệu, báo metric cùng quy tắc và có ví dụ lỗi biên.

```python
configs = ("có đường nối", "bỏ thông tin đường nối")
for config in configs:
    torch.manual_seed(7)
    # TODO: khởi tạo biến thể, huấn luyện và đánh giá trên cùng ảnh mới
    pass
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Semantic segmentation trả gì? | Một lớp trên mỗi pixel. |
| Skip nối theo trục nào? | Kênh sau khi lưới khớp nhau. |
| Shape logits? | [N, C, H, W]. |
| Nhãn ID đưa vào CE? | Long, dạng [N, H, W]. |
| Giải mã logits ra mask? | Argmax theo trục lớp. |

## Đọc thêm và câu hỏi chuyển bài

Nếu mặt nạ có màu hoặc ID rời rạc, đổi kích thước thế nào để giữ đúng nhãn? Tiếp tục ở [CV4.2](bai_cv4.02_nhan_mat_na_danh_gia.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **B**. Mỗi pixel có lớp. Ảnh và video là cấp tổng hợp. Hộp chỉ mô tả vùng bao.
2. **A**. Decoder tăng lưới. Encoder thường giảm lưới. Loss và nhãn tham gia chấm.
3. **C**. Nó chuyển tensor đặc trưng. Seed, ID và tốc độ học không chứa chi tiết không gian.
4. **C**. Logit là điểm mô hình. Tọa độ và split là dữ liệu. Xác suất cần phép chuẩn hóa.
5. **D**. Phép nối cộng số kênh thành 24. Các số còn lại bỏ qua một nhánh hoặc đếm số nhánh.
6. **A**. Một ID cho mỗi pixel của mỗi ảnh. B nhầm batch với lớp, C giữ trục lớp, D bỏ batch.
7. **C**. Điểm lớn nhất là 1 ở chỉ số 2. Hai lớp đầu có điểm thấp hơn và lớp 3 không tồn tại.
8. **B**. Mỗi exp bằng 1 trên tổng 2. Các giá trị còn lại không phải kết quả của phép chuẩn hóa.
9. **D**. Tăng tới lưới đích. Tăng đôi chỉ được 16, đổi batch không sửa lưới, bỏ nhánh đổi kiến trúc.
10. **A**. Loss giảm cho thấy cập nhật có ích trên ảnh đó. B, C và D cần thêm đánh giá hoặc sai điều kiện.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Lưới pooling là 7 × 8. Logits trở về 15 × 17.

```python
sample = torch.zeros(2, 1, 15, 17)
assert TinyUNet()(sample, trace=True).shape == (2, 2, 15, 17)
```

#### Bài 2 – Trung bình

Đổi trimap 1–3 thành ba lớp 0–2. Ô này kiểm tra hợp đồng tensor, chưa đo chất lượng.

```python
import numpy as np
from PIL import Image
from torchvision.datasets import OxfordIIITPet

pets = OxfordIIITPet("data", target_types="segmentation", download=True)
image, mask = pets[0]
x = image.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
y = mask.resize((64, 64), Image.Resampling.NEAREST)
x = torch.tensor(np.array(x), dtype=torch.float32)[None, None] / 255
y = torch.tensor(np.array(y), dtype=torch.long)[None] - 1
net = TinyUNet()
net.head = nn.Conv2d(8, 3, 1)
print(nn.CrossEntropyLoss()(net(x), y).item())
```

#### Bài 3 – Thử thách

Một cách cô lập thông tin của đường tắt là thay skip bằng torch.zeros_like(skip) trước khi ghép trong cấu hình đối chứng. Huấn luyện lại từ cùng khởi tạo cho mỗi cấu hình. Chấm Dice và xem ảnh chồng biên trên cùng tập giữ lại.
