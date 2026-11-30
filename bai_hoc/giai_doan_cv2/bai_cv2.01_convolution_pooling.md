# Bài CV2.1 – Tích chập và pooling trong CNN

> **CV2 · 2 buổi** · Buổi 1 tính tích chập và kích thước đầu ra. Buổi 2 dùng pooling và quan sát ảnh hưởng lên chi tiết nhỏ.

## Sau bài này bạn có thể

- Tính một ô đầu ra bằng cách nhân từng phần tử rồi cộng.
- Dự đoán shape của Conv2d từ số kênh, kernel, stride và padding.
- Tính số tham số, xác định vùng cảm nhận và giải thích chia sẻ trọng số.
- So sánh max pooling, average pooling và global average pooling trên cùng dữ liệu.

## Ôn nhanh

2 buổi. Buổi 1 tính tay và xác minh kích thước với PyTorch. Buổi 2 theo dõi vùng cảm nhận qua nhiều tầng.

Bài 3.10 giới thiệu CNN. CV1.2 đã quét bộ lọc trên ảnh và CV1.3 dùng Sobel. Ôn shape tensor và thứ tự NCHW ở bài 3.8.

## Tình huống thực tế

Một hệ thống đọc số kiện hàng thường gặp nét dọc ở nhiều vị trí. Bạn muốn dùng cùng một bộ dò cho mọi vị trí, rồi nén đầu ra để quyết định nhanh. Nếu nén quá mạnh, một nét phân biệt hai chữ số có thể biến mất.

## Trực giác

Tưởng tượng một tấm giấy có cửa sổ nhỏ. Bạn rà cửa sổ qua ảnh và chấm điểm tại mỗi chỗ. Điểm cao có thể biểu thị một cạnh hoặc nét. Sau đó bạn gom các điểm lân cận. Có thể giữ điểm cao nhất để giữ dấu hiệu mạnh, hoặc lấy trung bình để mô tả cả vùng.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Kernel | Nhân lọc | Ma trận 2 × 2 nhân với bốn pixel bên dưới cửa sổ. |
| Feature map | Bản đồ đặc trưng | Lưới điểm cho biết nét dọc mạnh ở vị trí nào. |
| Stride · Padding | Bước trượt · Đệm biên | Trượt 2 pixel mỗi lần, hoặc thêm 1 pixel đệm mỗi phía. |
| Weight sharing | Chia sẻ trọng số | Cùng một nhân lọc dò nét ở góc trái và góc phải. |
| Receptive field | Vùng cảm nhận | Hai lớp 3 × 3 liên tiếp có thể nhìn 5 × 5 pixel nguồn tại vị trí trong ảnh. |
| Pooling | Gộp vùng | Giữ max hoặc lấy trung bình trong vùng 2 × 2. |

### Từ một ô đến cả bản đồ

Một cửa sổ `[[1,2],[4,5]]` gặp nhân `[[1,0],[0,−1]]`. Nhân theo cặp rồi cộng với bias (độ lệch) bằng 0 cho `1×1 + 2×0 + 4×0 + 5×(−1) = −4`. Trượt sang phải một bước để tính ô tiếp theo. `Conv2d` trong PyTorch dùng **cross-correlation** (tương quan chéo), tức giữ nguyên thứ tự nhân khi trượt. Tên tích chập thường dùng trong CNN. Các đáp ứng là điểm đặc trưng trên thang số của mô hình.

Với tensor `(N,C,H,W)`, `N` là số ảnh, `C` số kênh, `H,W` là số hàng, cột. Mỗi bộ lọc thường có một mặt nhân cho từng kênh đầu vào, cộng tất cả đáp ứng rồi thêm một bias. Ví dụ ở cùng tọa độ, đáp ứng kênh 1 là 2, kênh 2 là 5, bias là −1, đầu ra của bộ lọc là 6. Bốn bộ lọc khác nhau cho bốn kênh ra.

### Tính shape và số trọng số

Với một trục, `O = floor((I + 2P − D(K−1) − 1)/S) + 1`. `I,O` là số ô vào và ra, `P` là số ô đệm mỗi phía, `K` là số phần tử nhân, `S` là số ô bước trượt, `D` là dilation (khoảng cách giữa hai vị trí nhân liên tiếp, mặc định 1). Ví dụ `I=7,K=3,P=1,S=2,D=1` cho `floor(6/2)+1=4`. Tính riêng chiều còn lại. Với kernel 3, dilation 2, ba vị trí lấy mẫu là 0, 2, 4 nên nhân trải trên bề rộng 5 pixel.

Với tích chập thường có bias, số tham số là `C_out × (C_in × K_h × K_w + 1)`. Ví dụ 3 kênh vào, 8 kênh ra, nhân 3 × 3 có `8 × (3×3×3+1)=224` tham số. Đổi ảnh 32 × 32 thành 64 × 64 vẫn dùng 224 số đã học. Số vị trí cần tính tăng. ReLU thường theo sau tích chập để đưa điểm âm về 0 và tạo phi tuyến.

Vùng cảm nhận tích lũy qua lớp. Một lớp 3 × 3 stride 1 nhìn ba ô trên một trục. Lớp 3 × 3 tiếp theo nhìn ba đầu ra sát nhau, nên khoảng đầu vào trải từ 0 đến 4, tổng năm ô. Nếu có stride lớn sớm, mỗi điểm kế tiếp nhìn các vùng nguồn cách xa nhau hơn.

### Nén bằng pooling

Trên vùng `[[1,3],[2,6]]`, max pooling cho 6 và average pooling cho `(1+3+2+6)/4=3`. Với kernel và stride đều 2, ảnh 8 × 8 ra 4 × 4, giữ nguyên số kênh. Max giúp dấu hiệu mạnh nổi bật, kể cả điểm nhiễu. Average làm dịu cực trị nhưng có thể làm yếu nét hiếm. Global average pooling lấy trung bình cả mặt phẳng từng kênh. Tensor `(4,16,8,8)` thành `(4,16,1,1)` với `AdaptiveAvgPool2d(1)`. Vị trí chi tiết đã được gộp, nên dùng ở bước tạo vector phân loại.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các ô mẫu chạy trên CPU. Chạy lại từ đầu để đặt lại seed.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Chuẩn bị thư viện

Ô đầu tiên. Dùng CPU. Seed 21 áp dụng cho trọng số ngẫu nhiên trong các ô sau.

```python
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

torch.manual_seed(21)
torch.set_num_threads(2)
```

### Ô 2 – Tự quét nhân và đối chiếu Conv2d

Sau Ô 1. Ảnh tự tạo 3 × 3, nhân 2 × 2. Mỗi vị trí được nhân rồi cộng.

```python
image = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
kernel = np.array([[1, 0], [0, -1]], dtype=np.float32)
manual = np.empty((2, 2), dtype=np.float32)
for y in range(2):
    for x in range(2):
        window = image[y:y+2, x:x+2]
        manual[y, x] = (window * kernel).sum()

conv = nn.Conv2d(1, 1, 2, bias=False)
with torch.no_grad():
    # Trục trọng số là kênh ra, kênh vào, cao, rộng.
    conv.weight.copy_(torch.from_numpy(kernel)[None, None])
    result = conv(torch.from_numpy(image)[None, None])
np.testing.assert_allclose(manual, result[0, 0].numpy())
print(manual)
print(tuple(result.shape))
```

```text
[[-4. -4.]
 [-4. -4.]]
(1, 1, 2, 2)
```

### Ô 3 – Kiểm tra công thức kích thước và tham số

Sau Ô 1. Tensor tự tạo có hai ảnh ba kênh, cao 7, rộng 9.

```python
layer = nn.Conv2d(3, 8, 3, stride=2, padding=1)
batch = torch.zeros(2, 3, 7, 9)
print("Đầu ra:", tuple(layer(batch).shape))
print("Tham số:", sum(p.numel() for p in layer.parameters()))
```

```text
Đầu ra: (2, 8, 4, 5)
Tham số: 224
```

### Ô 4 – So pooling trên một chữ số thật

Sau Ô 1. Dữ liệu Digits có ảnh xám 8 × 8, giá trị 0–16. Hình dùng chung thang 0–1. Quan sát chỗ nét mảnh bị gộp vào nền. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
digits = load_digits()
sample = torch.tensor(digits.images[0], dtype=torch.float32)[None, None]
sample = sample / 16
maximum = nn.MaxPool2d(2)(sample)
average = nn.AvgPool2d(2)(sample)
global_mean = nn.AdaptiveAvgPool2d(1)(sample)
print("Shape:", [tuple(t.shape) for t in (sample, maximum, average)])
print("Trung bình toàn ảnh:", round(global_mean.item(), 4))
fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, t, title in zip(axes, [sample, maximum, average],
                        ["Gốc", "Max", "Trung bình"]):
    ax.imshow(t[0, 0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
plt.show()
```

```text
Shape: [(1, 1, 8, 8), (1, 1, 4, 4), (1, 1, 4, 4)]
Trung bình toàn ảnh: 0.2871
```

### Ô 5 – Đo vùng cảm nhận qua hai tầng

Sau Ô 4. Dựng hai tầng tuyến tính với trọng số toàn số 1. Lấy gradient của phần tử giữa đầu ra theo ảnh vào. Tọa độ có gradient khác 0 cho biết pixel nào ảnh hưởng tới phần tử đó trong thí nghiệm.

```python
probe = torch.zeros(1, 1, 9, 9, requires_grad=True)
rf_layers = nn.Sequential(
    nn.Conv2d(1, 1, 3, stride=2, padding=1, bias=False),
    nn.Conv2d(1, 1, 3, padding=1, bias=False),
)
with torch.no_grad():
    for stage in rf_layers:
        stage.weight.fill_(1)
field = rf_layers(probe)
gradient, = torch.autograd.grad(field[0, 0, 2, 2], probe)
rows, cols = gradient[0, 0].nonzero(as_tuple=True)
print(field.shape, int(rows.min()), int(rows.max()))
print(int(cols.min()), int(cols.max()), rows.numel())
```

```text
torch.Size([1, 1, 5, 5]) 1 7
1 7 49
```

**Tự kiểm tra.** Tầng thứ nhất cho vùng 3 × 3 và bước 2 trên ảnh gốc. Tầng thứ hai nhìn ba vị trí theo mỗi trục, tăng chiều vùng thêm 4 pixel. Dự đoán kích thước nếu đổi stride tầng đầu thành 1.

## Phân tích kết quả và lỗi

Ở Ô 2, bốn điểm đều bằng −4 vì mỗi cửa sổ có chênh lệch theo đường chéo giống nhau. Một bản đồ đặc trưng có thể chứa giá trị âm trước ReLU. Ở Ô 4, ảnh co từ 8 × 8 xuống 4 × 4. Ô max sẽ sáng hơn ô trung bình nếu chỉ một phần nhỏ của cửa sổ có nét đậm. Số 0,2871 từ global pooling tóm tắt cường độ toàn ảnh. Nếu đổi vị trí nét mà tổng cường độ giữ nguyên, con số này có thể bằng nhau.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Conv2d báo sai số kênh | In shape và kiểm tra trục C. Với ảnh HWC, đổi sang CHW rồi thêm trục batch. |
| Đầu ra nhỏ hơn dự kiến | Tính từng trục, dùng phép làm tròn xuống và kiểm tra stride. |
| Kernel lớn hơn vùng hợp lệ | Giảm kernel, tăng kích thước đầu vào hoặc chọn padding có chủ đích. |
| Nét mảnh biến mất | So bản đồ trước và sau pooling. Thử giảm stride hoặc gộp muộn hơn. |

## Ứng dụng thực tế

- Đọc mã in dùng bộ dò nét chia sẻ giữa các vị trí.
- Kiểm tra bề mặt giữ bản đồ độ phân giải cao để học vết xước nhỏ.
- Phân loại ảnh sản phẩm nén đặc trưng bằng global average pooling trước lớp dự đoán.

## Tóm tắt

1. Nhân lọc trượt qua lưới để tạo bản đồ đặc trưng.
2. Số lọc quyết định số kênh ra. Padding và stride tác động shape.
3. Ghép nhiều lớp mở rộng vùng cảm nhận.
4. Pooling giảm kích thước không gian và giữ số kênh.

```text
NCHW → tích chập → ReLU → bản đồ đặc trưng → pooling → vector
```

## Trắc nghiệm

### Nhớ và hiểu

1. Mỗi bộ lọc thường tạo gì? **A.** Một lớp nhãn · **B.** Một kênh đặc trưng · **C.** Một ảnh đầu vào · **D.** Một batch
2. Stride là gì? **A.** Độ dài batch · **B.** Số nhãn · **C.** Bước trượt nhân · **D.** Giá trị bias
3. Pooling 2D thông thường giữ trục nào? **A.** C · **B.** H luôn · **C.** W luôn · **D.** Mọi trục luôn
4. Tích chập dùng chia sẻ trọng số theo đâu? **A.** Mọi lớp · **B.** Mọi bộ lọc · **C.** Mọi nhãn · **D.** Các vị trí của cùng một bộ lọc

### Vận dụng

5. I=8, K=3, P=1, S=2, D=1 cho O bao nhiêu? **A.** 3 · **B.** 4 · **C.** 5 · **D.** 8
6. Nhân 3 × 3 với 2 kênh vào, 4 ra và bias có bao nhiêu tham số? **A.** 18 · **B.** 36 · **C.** 72 · **D.** 76
7. Max của [1,3,2,6] là bao nhiêu? **A.** 1 · **B.** 3 · **C.** 6 · **D.** 12
8. Batch 5 × 16 × 7 × 7 qua AdaptiveAvgPool2d(1) ra gì? **A.** (5,16,1,1) · **B.** (16,1,1) · **C.** (5,1,7,7) · **D.** (5,16)

### Phân tích

9. Ảnh to gấp đôi mỗi chiều, giữ cấu hình tích chập. Số tham số ra sao? **A.** Gấp bốn · **B.** Gấp hai · **C.** Không đổi · **D.** Giảm nửa
10. Sau pooling sớm, vết xước nhỏ biến mất. Thử gì? **A.** Tăng stride · **B.** Giảm stride hoặc gộp muộn · **C.** Tăng số lớp nhãn · **D.** Đổi thứ tự batch

## Bài tập thực hành

### Bài 1 · Tính shape với dilation

Sau Ô 1. Dự đoán kích thước với ảnh 9 × 9, kernel 3, dilation 2, stride 1, padding 0. Kiểm tra bằng Conv2d.

```python
# TODO: Tính bề rộng nhân hiệu dụng và kiểm tra shape.
```

### Bài 2 · Hai bộ dò cạnh trên ảnh Digits

Sau Ô 4. Dùng một ảnh khác, hai kernel Sobel ngang và dọc từ CV1.3. Vẽ hai bản đồ, mô tả vùng có đáp ứng mạnh.

```python
# TODO: Tạo hai nhân, dùng cùng ảnh và vẽ độ lớn đáp ứng.
```

### Bài 3 · Kiểm tra nhạy với dịch chuyển

Sau Ô 1. Tạo hai ảnh chỉ khác vị trí của một điểm sáng. So max pooling khi điểm dịch trong cùng ô gộp và khi vượt biên ô. Nộp ba bản đồ và giải thích giới hạn ổn định theo vị trí.

```python
# TODO: Tạo một ảnh gốc và hai bản dịch, in các bản đồ pooling.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Conv2d nhận shape điển hình? | N, C, H, W. |
| Một lọc tạo bao nhiêu kênh? | Một. |
| Padding là gì? | Giá trị đệm quanh ảnh. |
| Max pooling giữ gì? | Giá trị lớn nhất mỗi vùng. |
| Global average pooling giữ số gì? | Một trung bình cho mỗi kênh. |

## Đọc thêm và chuẩn bị bài sau

Khi đã biết từng lớp làm gì, ta sẽ ghép chúng thành một kiến trúc đọc chữ số. [Tài liệu Conv2d của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — Một bộ lọc cho một kênh. A là đầu ra tác vụ, C là nguồn, D là nhóm ảnh.
2. **C** — Stride đo bước theo trục không gian. A, B và D thuộc các phần khác.
3. **A** — Nó áp độc lập trên mỗi kênh. H và W có thể đổi nên B, C và D sai.
4. **D** — Cùng nhân quét nhiều vị trí. A, B và C gộp những đối tượng có thể dùng trọng số khác nhau.
5. **B** — floor(7/2)+1 bằng 4. A thiếu ô đầu, C làm tròn lên, D tương ứng bước 1.
6. **D** — 4×(2×9+1)=76. A chỉ một bộ lọc và thiếu bias, B thiếu kênh vào, C thiếu bias.
7. **C** — 6 lớn nhất. A là min, B trung bình, D tổng.
8. **A** — Pooling giữ N và C cùng hai trục không gian độ dài 1. B mất N, C gộp kênh, D còn cần flatten.
9. **C** — Nhân được dùng lại ở nhiều vị trí. A và B nhầm số vị trí với số trọng số, D không có cơ sở.
10. **B** — Giữ lưới dày hơn để giữ chi tiết. A nén thêm, C và D không phục hồi vị trí đã mất.

### Bài 1 · Tính shape với dilation

Nhân trải trên 5 ô nên còn 5 vị trí mỗi trục.

```python
dilated = nn.Conv2d(1, 1, 3, dilation=2)
assert tuple(dilated(torch.zeros(1, 1, 9, 9)).shape) == (1, 1, 5, 5)
```

### Bài 2 · Hai bộ dò cạnh trên ảnh Digits

Dùng trị tuyệt đối để thấy cả cạnh tăng và giảm sáng.

```python
from torch.nn.functional import conv2d

gx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])
kernels = torch.stack([gx, gx.T])[:, None]
digit = torch.tensor(digits.images[1], dtype=torch.float32)[None, None]
maps = conv2d(digit / 16, kernels, padding=1).abs()
fig, axes = plt.subplots(1, 2)
for ax, response in zip(axes, maps[0]):
    ax.imshow(response, cmap="gray", vmin=0, vmax=4)
    ax.axis("off")
plt.show()
```

### Bài 3 · Kiểm tra nhạy với dịch chuyển

Hai vị trí đầu ở cùng ô 2 × 2. Vị trí thứ ba thuộc ô khác.

```python
for col in (0, 1, 2):
    signal = torch.zeros(1, 1, 4, 4)
    signal[0, 0, 0, col] = 1
    print(col, nn.MaxPool2d(2)(signal)[0, 0].tolist())
```
