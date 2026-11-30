# Bài CV2.3 – ResNet và EfficientNet

> **CV2 · 2 buổi** · Buổi 1 đọc đường tắt và gradient. Buổi 2 đọc MBConv và cách mở rộng kích thước mô hình.

## Sau bài này bạn có thể

- Giải thích phép cộng residual và nhận ra lúc cần chiếu nhánh tắt.
- Tính tay gradient trong một ví dụ residual đơn giản.
- Tính chi phí trọng số của depthwise và pointwise convolution.
- So độ sâu, bề rộng, độ phân giải và số tham số khi đọc một kiến trúc.

## Ôn nhanh

2 buổi. Buổi 1 đọc đường tắt và gradient. Buổi 2 kiểm tra lớp tách kênh, MBConv và chi phí khi đổi độ phân giải.

CV2.1 đã tính shape, tham số tích chập và pooling. CV2.2 đã tách thân và đầu phân loại. Ôn quy tắc dây chuyền ở bài 3.4 và BatchNorm ở bài 3.7.

## Tình huống thực tế

Một mô hình kiểm tra sản phẩm cần nhận ra lỗi tinh vi hơn. Tăng số lớp có thể giúp biểu diễn phức tạp hơn, nhưng tối ưu khó lên. Tăng độ phân giải giúp giữ vết nhỏ, nhưng tăng chi phí. ResNet và EfficientNet giải quyết hai phần khác nhau của quyết định này.

## Trực giác

Đường tắt giữ một bản tín hiệu cũ để khối hiện tại bổ sung phần còn thiếu. EfficientNet cân đối số khối, số kênh và độ chi tiết ảnh khi tăng ngân sách. Hãy đọc cả cách tín hiệu đi qua một khối và cách nhiều khối ghép với nhau.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Residual block | Khối phần dư | Cộng đầu vào với tín hiệu đã qua hai tích chập. |
| Skip connection | Đường nối tắt | Chuyển một bản đặc trưng trực tiếp tới phép cộng. |
| Projection | Phép chiếu | Conv 1 × 1, stride 2 giúp hai nhánh có cùng shape. |
| Depthwise convolution | Tích chập riêng theo kênh | Một nhân 3 × 3 cho mỗi kênh trong ví dụ. |
| Pointwise convolution | Tích chập tại từng vị trí | Conv 1 × 1 trộn thông tin giữa các kênh. |
| Compound scaling | Tăng quy mô phối hợp | Tăng số khối, số kênh và kích thước ảnh theo cùng một ngân sách. |

### Học phần biến đổi cần bổ sung

Viết `y=F(x)+x` cho khối có nhánh đồng nhất. `x,y` là đặc trưng đầu vào và đầu ra trước kích hoạt cuối trong khối ResNet-18, `F(x)` là phần biến đổi được học. Với số vô hướng `x=2` và `F(x)=0,1x`, ta được `y=2,2`. Gradient tại ví dụ tuyến tính là `dy/dx = dF/dx + 1 = 1,1`. Nếu chỉ qua `F`, độ dốc là 0,1. Số 1 là đạo hàm của nhánh đồng nhất. Trong mạng thật, gradient phụ thuộc cả phép chiếu, BatchNorm, kích hoạt và các lớp xung quanh. Đường tắt tạo thêm đường truyền gradient, mức độ dễ học vẫn cần đo. [Bài báo ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)

ResNet-18 dùng hai Conv 3 × 3 trong mỗi BasicBlock (khối cơ bản). Tại chặng đầu giữ size, cộng từng vị trí của hai tensor cùng shape. Ở đầu chặng sau, nếu nhánh chính đổi từ `(N,64,16,16)` sang `(N,128,8,8)` thì nhánh tắt dùng Conv 1 × 1 stride 2 và BatchNorm để khớp. ResNet sâu hơn như ResNet-50 có bottleneck (khối thắt), thường theo nhịp 1 × 1, 3 × 3, 1 × 1. Đọc khối cụ thể trước khi đếm tham số.

### MBConv và trộn thông tin giữa các kênh

Với tích chập thường 3 × 3 đi từ 16 đến 32 kênh, bỏ bias, có `16×32×9=4.608` trọng số. Một depthwise 3 × 3 với một nhân mỗi kênh dùng `16×9=144`. Tiếp theo pointwise 16 → 32 có `16×32=512`, tổng 656 trọng số. Phép tính chỉ so hai cách xây một đường từ vào đến ra. Tốc độ thực còn chịu chi phí đọc ghi bộ nhớ và hỗ trợ toán tử theo thiết bị.

**MBConv** (mobile inverted bottleneck, khối thắt đảo cho thiết bị gọn) thường mở rộng số kênh bằng 1 × 1, lọc riêng theo kênh, rồi chiếu về ít kênh hơn bằng 1 × 1. EfficientNet đời đầu dùng thêm **Squeeze-and-Excitation** (gộp và cân lại kênh). Khối tóm tắt mỗi kênh bằng trung bình không gian, tính hệ số và nhân vào kênh. Ví dụ hệ số 0,5 làm một đáp ứng 4 thành 2. Khi stride 1 và shape khớp, MBConv có thể cộng đường tắt. Công thức 656 phía trên bỏ bước mở rộng và phần cân lại kênh.

### Ba trục tăng quy mô

- **Depth (độ sâu)** tăng số lớp hoặc số khối.
- **Width (bề rộng)** tăng số kênh.
- **Resolution (độ phân giải)** tăng số pixel theo hai chiều.

Với tích chập thường, ước lượng số phép nhân tỉ lệ với `H_out × W_out × C_in × C_out × K²`. Hai chiều đầu là số vị trí đầu ra, hai C là số kênh và `K²` là số phần tử của nhân vuông. Nhân đôi hai chiều ảnh làm số vị trí tăng xấp xỉ bốn lần nếu các cấu hình còn lại giữ nguyên. Nhân đôi cả số kênh vào và ra cũng làm phần tích kênh tăng bốn lần. EfficientNet tìm một cách phối hợp ba trục từ kiến trúc cơ sở B0. Bài báo dùng `d=α^φ, w=β^φ, r=γ^φ`, với `d,w,r` là hệ số không đơn vị so với mạng cơ sở và `φ` là mức tăng ngân sách. `α,β,γ` điều khiển mỗi trục sao cho `αβ²γ²≈2`, tức tăng `φ` một đơn vị làm chi phí ước lượng gần gấp đôi. Để tính tay, giả sử `α=1,25`, `β=1,1`, `γ=1,15` và `φ=1`. Chi phí tương đối là `1,25×1,1²×1,15²≈2`. Đây là bộ số minh họa công thức. Làm tròn kênh, chi phí khối depthwise và phần cứng sẽ làm số thực thay đổi. [Bài báo EfficientNet](https://proceedings.mlr.press/v97/tan19a.html)

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các ô mẫu chạy trên CPU. Chạy lại từ đầu để đặt lại seed.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Nạp PyTorch

Ô đầu tiên. CPU và seed 23. Các mô hình torchvision ở bài này khởi tạo ngẫu nhiên.

```python
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0, resnet18
from sklearn.datasets import load_digits

torch.set_num_threads(2)
torch.manual_seed(23)
```

### Ô 2 – Đo đường gradient bằng một số vô hướng

Sau Ô 1. So hai công thức tại x=2. In đầu ra và đạo hàm xấp xỉ theo lý thuyết.

```python
x = torch.tensor(2.0, requires_grad=True)
plain = 0.1 * x
residual = plain + x
for name, value in [("Thường", plain), ("Có đường tắt", residual)]:
    dy_dx, = torch.autograd.grad(value, x, retain_graph=True)
    print(name, round(value.item(), 2), round(dy_dx.item(), 2))
```

```text
Thường 0.2 0.1
Có đường tắt 2.2 1.1
```

### Ô 3 – Đo một lớp tách theo kênh

Sau Ô 1. So số trọng số và kích thước của tích chập thường với chuỗi depthwise và pointwise. Không cần dữ liệu ảnh.

```python
dense = nn.Conv2d(16, 32, 3, padding=1, bias=False)
separable = nn.Sequential(
    # groups=16 tách 16 kênh đầu vào thành 16 nhóm độc lập.
    nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
    nn.Conv2d(16, 32, 1, bias=False)
)
dummy = torch.zeros(2, 16, 8, 8)
for conv in (dense, separable):
    print(tuple(conv(dummy).shape), sum(p.numel() for p in conv.parameters()))
```

```text
(2, 32, 8, 8) 4608
(2, 32, 8, 8) 656
```

### Ô 4 – Xem shape trong kiến trúc torchvision

Sau Ô 1. Dùng batch giả N=1, RGB 64 × 64. Hai mô hình vẫn dùng đầu phân loại 1.000 lớp. Số tham số là của đúng bản cài đặt trong ô này.

```python
resnet = resnet18(weights=None).eval()
efficient = efficientnet_b0(weights=None).eval()
image = torch.zeros(1, 3, 64, 64)
with torch.inference_mode():
    stem = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(image))))
    first = resnet.layer1(stem)
    second = resnet.layer2(first)
    print("ResNet qua hai chặng:", tuple(first.shape), tuple(second.shape))
    print("EfficientNet trước gộp:", tuple(efficient.features(image).shape))
    for model in (resnet, efficient):
        params = sum(p.numel() for p in model.parameters())
        print(tuple(model(image).shape), params)
```

```text
ResNet qua hai chặng: (1, 64, 16, 16) (1, 128, 8, 8)
EfficientNet trước gộp: (1, 1280, 2, 2)
(1, 1000) 11689512
(1, 1000) 5288548
```

### Ô 5 – Đổi độ phân giải, giữ nguyên trọng số

Sau Ô 4. Đưa ảnh ba kênh cỡ 64 và 128 qua EfficientNet-B0. Đo số phần tử của bản đồ đầu tiên và số tham số mạng. Với cùng lớp tích chập, tăng gấp đôi chiều ngang và chiều dọc thường tăng số vị trí tính lên khoảng bốn lần.

```python
params = sum(p.numel() for p in efficient.parameters())
with torch.inference_mode():
    for side in (64, 128):
        stem = efficient.features[0](torch.zeros(1, 3, side, side))
        print(side, tuple(stem.shape), stem.numel(), params)
```

```text
64 (1, 32, 32, 32) 32768 5288548
128 (1, 32, 64, 64) 131072 5288548
```

**Tự kiểm tra.** Tách số tham số khỏi số phần tử trung gian. Thông lượng thực tế còn phụ thuộc toán tử, thiết bị và batch size.

## Phân tích kết quả và lỗi

Hai lớp ở Ô 3 cùng tạo tensor 2 × 32 × 8 × 8 dù chuỗi tách kênh dùng ít trọng số hơn. Đến Ô 4, EfficientNet-B0 có khoảng 5,3 triệu tham số và ResNet-18 có khoảng 11,7 triệu với head 1.000 lớp. Đây là số đếm của hai kiến trúc. Muốn chọn cho một máy cụ thể, cần đo cả độ trễ, bộ nhớ và chất lượng trên cùng nhiệm vụ.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Hai nhánh residual không cộng được | Kiểm tra đủ N, C, H, W. Chiếu nhánh tắt khi đổi số kênh hoặc stride. |
| Số kênh không chia hết cho groups | Chọn groups khớp quy tắc Conv2d. Depthwise mẫu dùng groups bằng số kênh vào. |
| Mô hình ít tham số nhưng chạy chậm | Đo thời gian với cùng batch, kích thước ảnh và thiết bị sau lượt làm nóng. |
| Đầu ra từ mô hình ngẫu nhiên bị hiểu là phân loại | Dùng đầu ra trong bài để kiểm tra shape. Muốn đánh giá cần trọng số học từ dữ liệu. |

## Ứng dụng thực tế

- Máy kiểm tra ảnh công nghiệp dùng đường tắt để xây thân sâu hơn.
- Ứng dụng di động đo độ trễ thực khi cân nhắc mô hình nhỏ và toán tử depthwise.
- Phân loại ảnh nông sản chọn độ phân giải đủ thấy vết nhỏ trong ngân sách bộ nhớ.

## Tóm tắt

1. ResNet học biến đổi bổ sung và cộng đường tắt.
2. Nhánh tắt có thể chiếu để khớp kích thước.
3. Depthwise xử lý kênh riêng, pointwise trộn kênh.
4. EfficientNet cân đối độ sâu, bề rộng và độ phân giải.

```text
ResNet       → nhánh xử lý + đường tắt → khối đa chặng
EfficientNet → MBConv → đổi độ sâu, bề rộng, độ phân giải
```

## Trắc nghiệm

### Nhớ và hiểu

1. Biểu thức nhánh đồng nhất trong một khối residual là gì? **A.** F(x)+x · **B.** F(x)×x · **C.** x−F(x) · **D.** F(F(x))
2. Pointwise thường dùng nhân nào? **A.** 3 × 3 · **B.** 5 × 5 · **C.** 1 × 1 · **D.** 7 × 7
3. Ba trục tăng quy mô của EfficientNet là gì? **A.** Batch, epoch, loss · **B.** Depth, width, resolution · **C.** H, S, V · **D.** Train, val, test
4. Depthwise trong bài xử lý kênh thế nào? **A.** Mỗi kênh có nhân riêng · **B.** Cộng tất cả kênh trước · **C.** Chỉ giữ kênh đỏ · **D.** Đổi kênh thành nhãn

### Vận dụng

5. F(x)=0,1x và x=3. Đầu ra residual là gì? **A.** 0,3 · **B.** 2,7 · **C.** 3 · **D.** 3,3
6. Nhánh chính đổi từ (64,16,16) đến (128,8,8). Chọn đường tắt nào? **A.** Identity · **B.** Conv 1 × 1, 128 kênh, stride 2 · **C.** Conv 1 × 1, 128 kênh, stride 1 · **D.** Conv 1 × 1, 64 kênh, stride 2
7. Depthwise 3 × 3 với 8 kênh, bỏ bias và một nhân mỗi kênh, có bao nhiêu trọng số? **A.** 8 · **B.** 9 · **C.** 72 · **D.** 576
8. Nếu H và W của bản đồ ra đều gấp đôi, giữ mọi yếu tố khác, số phép nhân lớp thường tăng bao nhiêu? **A.** Không đổi · **B.** Gấp hai · **C.** Gấp ba · **D.** Gấp bốn

### Phân tích

9. Mô hình A ít tham số hơn B. Kiểm tra gì để kết luận A chạy nhanh hơn? **A.** Benchmark cùng điều kiện · **B.** Đếm tên lớp · **C.** Xem số nhãn · **D.** So màu ảnh
10. Residual trong ví dụ tuyến tính có gradient 1,1. Kết luận nào phù hợp? **A.** Mọi khối ResNet luôn có gradient 1,1 · **B.** Gradient qua đường tắt đóng góp 1 trong ví dụ · **C.** BatchNorm luôn bị bỏ · **D.** Mạng không cần đánh giá

## Bài tập thực hành

### Bài 1 · Tính hai nhánh khi size đổi

Sau Ô 4. Lấy khối đầu chặng layer2. Chạy riêng phép chiếu và khối trên first, rồi so shape.

```python
# TODO: So block.downsample(first).shape và block(first).shape.
```

### Bài 2 · Đọc đặc trưng từ ảnh Digits

Sau Ô 4. Lấy 4 ảnh thật, đổi thành ba kênh và phóng 64 × 64. Thay đầu ResNet bằng Identity để xem vector. Nêu vì sao trọng số ngẫu nhiên hạn chế cách diễn giải. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
# TODO: Chuẩn bị batch NCHW và lấy vector sau global pooling.
```

### Bài 3 · Đổi độ phân giải và đo bản đồ cuối

Sau Ô 4. Giữ EfficientNet và tăng ảnh từ 64 × 64 lên 128 × 128. Báo shape bản đồ cuối, số phần tử thay đổi và số trọng số có đổi hay không.

```python
# TODO: Chạy features ở hai độ phân giải và đếm numel.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Residual cộng gì? | F(x) với đường tắt. |
| Khi nào cần chiếu đường tắt? | Khi hai nhánh cần đổi shape để cộng. |
| Depthwise trộn kênh không? | Mỗi nhóm xử lý một kênh trong ví dụ. |
| Pointwise trộn thế nào? | Conv 1 × 1 qua các kênh. |
| Ba trục EfficientNet? | Độ sâu, bề rộng, độ phân giải. |

## Đọc thêm và chuẩn bị bài sau

Kiến trúc đã chọn vẫn có thể học nhầm vị trí hoặc hướng quá cứng. Buổi CV2.4 đặt các biến đổi phù hợp vào tập train.

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — Khối cộng phần biến đổi với tín hiệu gốc. B nhân, C trừ, D áp biến đổi hai lần.
2. **C** — 1 × 1 trộn kênh tại một vị trí. A, B và D lấy cửa sổ không gian lớn hơn.
3. **B** — Ba trục mô tả kiến trúc và đầu vào. A là huấn luyện, C là màu, D là cách chia dữ liệu.
4. **A** — Một nhóm xử lý một kênh. B trộn sớm, C bỏ kênh và D là phân loại.
5. **D** — F(x)=0,3 rồi cộng 3. A bỏ nhánh tắt, B trừ, C bỏ F.
6. **B** — B đổi cả kênh lẫn kích thước. A giữ cả hai, C chỉ đổi kênh, D chỉ giảm kích thước.
7. **C** — 8×9=72. A đếm kênh, B chỉ một nhân, D giả định trộn mọi cặp kênh.
8. **D** — Mỗi vị trí cần cùng công việc, còn số vị trí tăng 2×2. A, B, C đếm thiếu.
9. **A** — Benchmark đo chi phí thực. B, C, D không đo thời gian thực thi.
10. **B** — Đây là đạo hàm của nhánh đồng nhất trong ví dụ. A tổng quát quá mức, C và D không suy ra từ phép tính.

### Bài 1 · Tính hai nhánh khi size đổi

Hai shape phải khớp tại phép cộng.

```python
block = resnet.layer2[0]
with torch.inference_mode():
    print(tuple(block.downsample(first).shape), tuple(block(first).shape))
```

### Bài 2 · Đọc đặc trưng từ ảnh Digits

Dùng mô hình riêng để giữ đầu phân loại của Ô 4.

```python
digits = load_digits()
images = torch.tensor(digits.images[:4], dtype=torch.float32)[:, None] / 16
images = F.interpolate(images, (64, 64), mode="bilinear", align_corners=False)
images = images.repeat(1, 3, 1, 1)
extractor = resnet18(weights=None).eval()
extractor.fc = nn.Identity()
with torch.inference_mode():
    print(tuple(extractor(images).shape))
```

### Bài 3 · Đổi độ phân giải và đo bản đồ cuối

Số phần tử bản đồ cuối tăng theo số ô. Trọng số được giữ nguyên.

```python
with torch.inference_mode():
    for size in (64, 128):
        fmap = efficient.features(torch.zeros(1, 3, size, size))
        print(size, tuple(fmap.shape), fmap.numel())
```
