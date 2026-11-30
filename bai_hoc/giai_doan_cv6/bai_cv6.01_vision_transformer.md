# Bài CV6.1 – Vision Transformer

> **CV6 · 2 buổi** · Buổi 1 tách patch và đặt mã vị trí. Buổi 2 tính attention, chạy mô hình nhỏ và đo chi phí.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Biến ảnh thành chuỗi patch embedding có mã vị trí.
- Tính một hàng self-attention và theo dõi đầu ra của ViT.
- Dự đoán chi phí attention khi đổi độ phân giải hoặc cỡ patch.

## Ôn nhanh kiến thức cần có

Ôn shape ảnh và convolution ở CV2.1, transfer learning ở CV2.5, Query–Key–Value ở 3.12.

## Mở đầu

Hai vết xước nhỏ cách xa nhau có thể cùng bắt nguồn từ một lỗi máy. Mạng cần liên hệ vùng ở hai phía tấm ảnh. Vision Transformer xử lý ảnh dưới dạng chuỗi vùng nhỏ để mỗi vùng có thể trao đổi thông tin với vùng khác.

## Trực giác

Cắt tấm ảnh thành các miếng rồi ghi vị trí vào mặt sau. Khi đọc một miếng, bạn có thể xem miếng khác để biết đó là một phần của vật nào. Các nhãn vị trí cho biết miếng nào kề nhau, ngay cả khi nhìn màu và hoa văn khó phân biệt.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Patch | Miếng ảnh | Ô ảnh cỡ cố định được lấy theo lưới. | Một ô 16 × 16 pixel. |
| Patch embedding | Vectơ biểu diễn patch | Chiếu giá trị patch phẳng sang kích thước ẩn D. | Patch RGB 16 × 16 có 768 giá trị trước phép chiếu. |
| Positional embedding | Vectơ vị trí | Thông tin vị trí được thêm vào token. | Phân biệt hai patch cùng màu ở hai góc. |
| Class token | Token tổng hợp lớp | Vectơ học được dùng để tổng hợp chuỗi cho phân loại trong ViT gốc. | Token CLS đưa qua đầu phân lớp. |
| Self-attention | Tự chú ý | Mỗi token tạo truy vấn và phối hợp giá trị từ chuỗi. | Patch bánh xe tham chiếu patch thân xe. |

### Từ ảnh sang chuỗi

Với ảnh H hàng, W cột, C kênh và patch vuông P pixel chia hết hai chiều, số patch $N=(H/P)(W/P)$. Mỗi patch phẳng có $P^2C$ giá trị. Phép chiếu tuyến tính ánh xạ từng patch sang D chiều và dùng chung trọng số. Convolution kernel P, stride P là một cách thực hiện phép chiếu. ViT gốc ghép thêm CLS và cộng mã vị trí cùng shape. Khối encoder dùng attention nhiều đầu, mạng truyền thẳng theo token, chuẩn hóa và nối dư. Đầu phân loại đọc CLS cuối. Các biến thể có thể gộp token khác cách. [Bài báo Vision Transformer](https://arxiv.org/abs/2010.11929)

### Một hàng attention và chi phí

Một query q so với mỗi key kⱼ bằng tích vô hướng chia $\sqrt{d_k}$, với dₖ là số chiều của key. Softmax chuẩn hóa các điểm không đơn vị thành trọng số. Sau đó cộng các value vⱼ có trọng số. Với dₖ=1, q=1, k=[1,0], v=[10,2], trọng số gần [0,731;0,269], đầu ra gần 7,85. Một attention dày đặc tạo N² cặp cho mỗi đầu nếu chưa tính CLS. Với ảnh 224 × 224 và P=16, N=196. Khi tăng lên 448 × 448, N=784 và số cặp tăng 16 lần. Đây là mức tăng số điểm attention. Thời gian và bộ nhớ thực tế còn phụ thuộc kernel, batch, số đầu, kích thước ẩn và phần MLP. Mã vị trí học theo lưới có thể cần nội suy khi đổi độ phân giải lúc chuyển mô hình.

## Thực hành Colab

### Ô 1 – Tách patch từ ảnh nhỏ

Dùng Python chuẩn. Ảnh mô phỏng một kênh 4 × 4. Thứ tự duyệt patch theo hàng rồi theo cột.

```python
def patchify(image, size):
    height, width = len(image), len(image[0])
    if height % size or width % size:
        raise ValueError("Cần kích thước ảnh chia hết cho patch")
    # Mỗi phần tử gồm vị trí lưới và các giá trị đã làm phẳng.
    return [((r // size, c // size),
             [image[y][x] for y in range(r, r + size)
              for x in range(c, c + size)])
            for r in range(0, height, size)
            for c in range(0, width, size)]


image = [list(range(i, i + 4)) for i in range(0, 16, 4)]
patches = patchify(image, 2)
print(len(patches), patches[0], patches[-1])
```

```text
4 ((0, 0), [0, 1, 4, 5]) ((1, 1), [10, 11, 14, 15])
```

### Ô 2 – Tính một query và số cặp

Dùng Python chuẩn, chạy độc lập. Trừ điểm lớn nhất trước exp để ổn định số.

```python
from math import exp, sqrt


def softmax(values):
    peak = max(values)
    terms = [exp(v - peak) for v in values]
    return [term / sum(terms) for term in terms]


def attend(query, keys, values):
    logits = [sum(a * b for a, b in zip(query, key, strict=True))
              / sqrt(len(query)) for key in keys]
    weights = softmax(logits)
    return sum(w * v for w, v in zip(weights, values, strict=True))


print(round(attend([1], [[1], [0]], [10, 2]), 3))
for width in (224, 448):
    tokens = (width // 16) ** 2
    print(tokens, tokens ** 2)
```

```text
7.848
196 38416
784 614656
```

### Ô 3 – Chạy đường đi của tensor trong ViT nhỏ

Dùng PyTorch và TorchVision có sẵn trên Colab. Dữ liệu mô phỏng, seed 20, mô hình chưa huấn luyện. In shape để kiểm tra đầu vào/đầu ra.

```python
import torch
from torchvision.models.vision_transformer import VisionTransformer

torch.manual_seed(20)
net = VisionTransformer(image_size=32, patch_size=8, num_layers=1,
                        num_heads=2, hidden_dim=32, mlp_dim=64,
                        num_classes=10).eval()
batch = torch.rand(2, 3, 32, 32)
with torch.inference_mode():
    print(tuple(net.conv_proj(batch).shape))
    print(tuple(net.encoder.pos_embedding.shape))
    print(tuple(net(batch).shape))
```

```text
(2, 32, 4, 4)
(1, 17, 32)
(2, 10)
```

## Lỗi thường gặp

- Nghĩ ảnh tăng gấp đôi chiều thì số patch chỉ gấp đôi. Tính cả số hàng và cột của lưới.
- Quên mã vị trí khi các patch giống nhau. Kiểm tra bằng cách hoán đổi patch và quan sát cách biểu diễn mã vị trí.
- Dùng ảnh khác kích thước cấu hình của ViT. Áp đúng tiền xử lý hoặc điều chỉnh mã vị trí theo tài liệu.

## Ứng dụng thực tế

- Nhận dạng ảnh linh kiện có chi tiết ở xa nhau.
- Mã hóa ảnh viễn thám làm đầu vào cho mô hình phân loại lớp phủ.

## Tóm tắt

- Patch tạo token và mã vị trí cho biết thứ tự trong ảnh.
- Self-attention phối hợp thông tin giữa token.
- Giảm P làm N tăng và chi phí cặp tăng theo bình phương.

```text
Ảnh → patch → chiếu tuyến tính → cộng vị trí và CLS → encoder → đầu phân lớp
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Patch là gì?

- A. Miếng ảnh trên lưới
- B. Một lớp dự đoán
- C. Tên camera
- D. Seed

**Câu 2.** CLS trong ViT gốc dùng ở đâu?

- A. Chỉ đổi màu
- B. Tổng hợp cho phân loại
- C. Đếm số ảnh
- D. Cấp độ sâu

**Câu 3.** Mã vị trí đóng vai trò gì?

- A. Tăng batch
- B. Chọn số lớp
- C. Cho biết thứ tự không gian
- D. Đổi RGB thành xám

**Câu 4.** Self-attention so query với gì?

- A. Nhãn thật
- B. Tên file
- C. Tốc độ học
- D. Các key

### Vận dụng

**Câu 5.** Ảnh 32×32, patch 8. Có bao nhiêu patch?

- A. 16
- B. 4
- C. 32
- D. 64

**Câu 6.** Patch RGB 4×4 chứa bao nhiêu giá trị trước chiếu?

- A. 16
- B. 48
- C. 12
- D. 4

**Câu 7.** 16 patch và thêm CLS. Có bao nhiêu token?

- A. 15
- B. 16
- C. 17
- D. 32

**Câu 8.** N tăng từ 100 lên 200. Số cặp attention tăng mấy lần?

- A. 1
- B. 2
- C. 8
- D. 4

### Phân tích

**Câu 9.** Hai ảnh có cùng patch nhưng tráo vị trí. Thành phần nào cho phép phân biệt bố cục?

- A. Vectơ vị trí
- B. Số lớp
- C. Seed
- D. Tiêu đề ảnh

**Câu 10.** Chi phí N² có đồng nghĩa thời gian gấp đúng 16 khi N gấp 4?

- A. Có với mọi kernel
- B. Cần đo vì còn kiến trúc và kernel
- C. Không có thêm chi phí nào
- D. Luôn gấp 4

## Bài tập thực hành

### Bài 1 – Cơ bản

Đổi patch size của ảnh ô 1 thành 4. In lưới và kiểm tra số giá trị.

```python
size = 4
# TODO: gọi patchify, kiểm tra số patch và số giá trị
```

### Bài 2 – Trung bình

Dùng ảnh thật 8 × 8 trong load_digits. So cấu hình P=2 và P=4. Ghi số patch và số cặp nếu thêm CLS. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
from sklearn.datasets import load_digits
sample = load_digits().images[0].tolist()
# TODO: so hai kích thước patch trên cùng một ảnh
```

### Bài 3 – Thử thách

So hai kích thước patch trên cùng bộ phân loại ViT nhỏ. Tiêu chí gồm shape, thời gian sau warmup và accuracy theo ít nhất hai seed.

```python
sizes = (4, 8)
# TODO: huấn luyện và đo hai cấu hình với cùng giao thức
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Patch embedding đổi gì? | Patch phẳng thành vectơ D chiều. |
| Khi P giảm nửa, N tăng ra sao? | Gấp 4 nếu kích thước ảnh giữ nguyên. |
| Mã vị trí để làm gì? | Phân biệt thứ tự trên lưới. |
| CLS đi vào đâu? | Đầu phân loại trong ViT gốc. |
| Self-attention chuẩn hóa điểm bằng gì? | Softmax theo key. |

## Đọc thêm và câu hỏi chuyển bài

Có thể học biểu diễn trước khi có nhãn lớp bằng cách nào? [Học tự giám sát cho ảnh](bai_cv6.02_hoc_tu_giam_sat_anh.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Patch chứa một vùng ảnh. B là nhãn, C là metadata và D điều khiển ngẫu nhiên.
2. **B**. Đầu phân loại đọc CLS. A, C, D không phải vai trò của token.
3. **C**. Mã vị trí phân biệt nơi patch xuất hiện. A, B, D là thao tác khác.
4. **D**. Query–key tạo điểm. Các lựa chọn kia không phải toán hạng của attention.
5. **A**. Mỗi chiều có 4, tổng 16. B đếm một chiều, C và D dùng sai lưới.
6. **B**. 4×4×3=48. A quên kênh, C nhầm một chiều, D là cỡ cạnh.
7. **C**. Cộng một vào 16. A trừ, B quên CLS, D nhân đôi.
8. **D**. Bình phương hệ số 2. A, B, C sai quy luật.
9. **A**. Mã vị trí gắn với lưới. B, C, D không cho biết vị trí.
10. **B**. N² đếm cặp. A, C, D khẳng định quá mức về thời gian.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Lưới có một patch chứa 16 giá trị.

```python
assert len(patchify(image, size)) == 1
assert len(patchify(image, size)[0][1]) == 16
```

#### Bài 2 – Trung bình

P=2 cho 16 patch và 289 cặp. P=4 cho 4 patch và 25 cặp.

```python
for p in (2, 4):
    count = len(patchify(sample, p))
    print(p, count, (count + 1) ** 2)
```

#### Bài 3 – Thử thách

Giữ split, độ phân giải, hidden dim và số lớp. Đổi kích cỡ patch và chạy riêng từng mô hình. Khi dùng GPU, đồng bộ trước và sau phép đo. Báo cùng cả accuracy và thời gian.
