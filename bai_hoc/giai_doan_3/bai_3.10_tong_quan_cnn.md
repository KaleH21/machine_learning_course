# Bài 3.10 – Tổng quan CNN

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *Mini-game đoán kết quả*

> 🧭 **Bài tổng quan.** Mục tiêu là hiểu **vì sao** CNN ra đời và **ý tưởng cốt lõi**, chạy thử một ví dụ nhỏ. Chi tiết về convolution, pooling và các kiến trúc nổi tiếng sẽ học kỹ ở nhánh CV (bài CV2.1–CV2.3).

## 🎯 Sau bài này bạn sẽ

- Giải thích được 2 vấn đề lớn khi dùng MLP cho ảnh: **quá nhiều tham số** và **mất cấu trúc không gian**.
- Tính tay một phép **tích chập (convolution)** 3×3 và một phép **max pooling** 2×2.
- Hiểu 2 ý tưởng cốt lõi của CNN: **chỉ nhìn vùng lân cận** và **dùng chung trọng số**.
- Tính được shape đầu ra của lớp `Conv2d` và số tham số của một CNN nhỏ.
- Huấn luyện thử một CNN 2 lớp trên MNIST bằng bộ khung của bài 3.9, so sánh với MLP.

---

## 1. Mini-game: dịch chuyển chữ số 🎲

Ta có hai mô hình đã huấn luyện 2 epoch trên MNIST (ảnh chữ số viết tay 28×28):
- **MLP** [784 – 128 – 10]: đạt **95,7%** trên tập test.
- **CNN** nhỏ (sẽ xây ở mục 6): đạt **97,9%**.

Giờ ta **dịch toàn bộ ảnh test sang phải vài pixel**. Với mắt người, chữ "7" dịch sang phải 3 pixel vẫn là chữ "7".

```text
  Ảnh gốc                 Dịch phải 3 pixel
  ┌────────────┐          ┌────────────┐
  │  ███████   │          │     ███████│
  │       ██   │          │          ██│
  │      ██    │          │         ██ │
  │     ██     │          │        ██  │
  │    ██      │          │       ██   │
  └────────────┘          └────────────┘
```

**Đoán:** khi dịch 3 pixel, accuracy của mỗi mô hình còn khoảng bao nhiêu?

| | Gốc | Dịch 3 pixel: bạn đoán? |
|---|---|---|
| MLP | 95,7% | ? |
| CNN | 97,9% | ? |

### Kết quả thật

```text
Dịch (pixel):    0       1       2       3       4
MLP:          95,7%   93,4%   75,8%   51,3%   30,3%
CNN:          97,9%   96,8%   92,0%   74,3%   52,9%
```

- **MLP sụp đổ:** dịch 3 pixel, accuracy chỉ còn **51%**, gần như đoán một nửa sai. Dịch 4 pixel còn 30%.
- **CNN chịu đựng tốt hơn nhiều:** dịch 2 pixel vẫn 92%, dịch 3 pixel còn 74%.
- CNN **không miễn nhiễm hoàn toàn** với dịch chuyển: nó vẫn giảm khi dịch xa. Cách khắc phục là cho mô hình học trên ảnh dịch chuyển ngẫu nhiên (Data Augmentation, bài CV2.4).

Vì sao chênh lệch lớn vậy? Phần còn lại của bài sẽ trả lời.

---

## 2. Vấn đề của MLP với ảnh

### 2.1. Vấn đề 1: quá nhiều tham số

MLP bắt đầu bằng việc **duỗi phẳng** ảnh thành vector (bài 1.8: ảnh 28×28 = 784 số), rồi nối **mọi pixel** với **mọi nơ-ron** lớp ẩn.

| Ảnh | Số đầu vào | Lớp ẩn 1.000 nơ-ron: số trọng số |
|---|---|---|
| MNIST 28×28 xám | 784 | 784.000 |
| Ảnh màu 224×224 (cỡ chuẩn cho CV) | 224×224×3 = 150.528 | **150 triệu**, chỉ cho một lớp |
| Ảnh điện thoại 4000×3000 màu | 36 triệu | 36 tỷ |

Quá nhiều tham số → tốn bộ nhớ, chậm, và cực dễ **overfit** (bài 3.7).

### 2.2. Vấn đề 2: mất cấu trúc không gian

Khi duỗi phẳng, pixel ở hàng 5 cột 10 và pixel ngay bên dưới nó (hàng 6 cột 10) cách nhau **28 vị trí** trong vector. MLP không hề biết hai pixel đó **nằm cạnh nhau**. Nó coi mỗi pixel là một đặc trưng **riêng biệt** với trọng số riêng.

Hậu quả: MLP học "chữ 7 có nét ngang **ở pixel số 150–160**". Dịch ảnh sang phải 3 pixel, nét ngang chuyển sang pixel 153–163, những trọng số **khác hẳn**. MLP như phải học lại từ đầu. Đó là lý do nó sụp đổ trong mini-game.

```text
  Điều ta muốn:  "Có một nét ngang ở phía trên"           (ở ĐÂU cũng được)
  MLP học được:  "Pixel 150, 151, ..., 160 sáng"           (đúng VỊ TRÍ đó)
```

---

## 3. Phép tích chập (Convolution)

### 3.1. Ví von: chiếc kính lúp dò tìm

Tưởng tượng bạn cầm một **kính lúp nhỏ 3×3** và một **mẫu cần tìm** (ví dụ: "cạnh dọc, tối bên trái, sáng bên phải"). Bạn trượt kính lúp qua **từng vị trí** của ảnh. Ở mỗi vị trí, bạn chấm điểm: "chỗ này giống mẫu đến mức nào?". Kết quả là một **bản đồ điểm**: chỗ nào có cạnh dọc thì điểm cao.

- Chiếc kính lúp kèm mẫu = **kernel** (bộ lọc).
- Bản đồ điểm = **feature map** (bản đồ đặc trưng).
- Vì dùng **cùng một kernel** ở mọi vị trí, cạnh dọc ở góc trái hay góc phải đều được phát hiện như nhau.

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| CNN (Convolutional Neural Network) | Mạng nơ-ron tích chập | Mạng nơ-ron dùng các lớp tích chập để xử lý dữ liệu dạng lưới (ảnh) | Mô hình nhận diện biển số xe |
| Convolution | Tích chập | Trượt một kernel nhỏ qua ảnh, tại mỗi vị trí nhân từng phần tử rồi cộng lại | Phát hiện cạnh dọc |
| Kernel / Filter | Bộ lọc | Ma trận trọng số nhỏ (thường 3×3), là thứ mạng **học** | [[−1,0,1],[−1,0,1],[−1,0,1]] |
| Feature map | Bản đồ đặc trưng | Đầu ra của một kernel trên toàn ảnh | Bản đồ "chỗ nào có cạnh dọc" |
| Channel | Kênh | Một "lớp" của ảnh hoặc feature map | Ảnh màu có 3 kênh R, G, B |
| Stride | Bước trượt | Mỗi lần kernel dịch đi bao nhiêu pixel | stride = 1 |
| Padding | Đệm viền | Thêm viền số 0 quanh ảnh để giữ kích thước | padding = 1 với kernel 3×3 |
| Pooling | Gộp | Thu nhỏ feature map bằng cách lấy max (hoặc trung bình) từng vùng nhỏ | Max pooling 2×2 |

### 3.2. Tính tay: phát hiện cạnh dọc

Ảnh xám 5×5: nửa trái tối (0), nửa phải sáng (9). Kernel 3×3 "cạnh dọc":

```text
  Ảnh (5×5)              Kernel (3×3)
  0  0  0  9  9          −1  0  1
  0  0  0  9  9          −1  0  1
  0  0  0  9  9          −1  0  1
  0  0  0  9  9
  0  0  0  9  9
```

**Vị trí (0, 0):** đặt kernel lên góc trên trái, nhân từng cặp rồi cộng:

```text
  Vùng ảnh     ×  Kernel          =  Tích từng ô
  0  0  0        −1  0  1            0  0  0
  0  0  0        −1  0  1            0  0  0       Tổng = 0
  0  0  0        −1  0  1            0  0  0
```

**Vị trí (0, 1):** trượt sang phải 1 pixel:

```text
  0  0  9        −1  0  1            0  0  9
  0  0  9        −1  0  1            0  0  9       Tổng = 27
  0  0  9        −1  0  1            0  0  9
```

**Vị trí (0, 2):** vùng ảnh là [0, 9, 9] ở mỗi hàng → −0 + 0 + 9 = 9 mỗi hàng → tổng **27**.

Kernel 3×3 trượt trên ảnh 5×5 có 3 vị trí mỗi chiều. Mọi hàng giống nhau, nên **feature map 3×3**:

```text
  0  27  27
  0  27  27
  0  27  27
```

**Đọc kết quả:** cột 0 bằng 0 (vùng toàn tối, **không có cạnh**). Cột 1 và 2 bằng 27 (vùng có **chuyển từ tối sang sáng**, đúng chỗ có cạnh dọc). Kernel đã "tìm thấy" cạnh.

```python
import torch
import torch.nn.functional as F

anh = torch.tensor([[0, 0, 0, 9, 9]] * 5, dtype=torch.float32).reshape(1, 1, 5, 5)   # (batch, kênh, cao, rộng)
kernel = torch.tensor([[-1, 0, 1]] * 3, dtype=torch.float32).reshape(1, 1, 3, 3)
print(F.conv2d(anh, kernel).squeeze())
```

**Kết quả mẫu:**

```text
tensor([[ 0., 27., 27.],
        [ 0., 27., 27.],
        [ 0., 27., 27.]])
```

> **Điểm mấu chốt:** ở đây ta **chọn tay** kernel phát hiện cạnh. Trong CNN, các số trong kernel là **trọng số được học** bằng backprop (bài 3.4), giống hệt trọng số của `nn.Linear`. Mạng tự tìm ra những mẫu hữu ích nhất cho bài toán.

### 3.3. Hai ý tưởng cốt lõi

| Ý tưởng | Nghĩa | Lợi ích |
|---|---|---|
| **Local connectivity** (Kết nối cục bộ) | Mỗi đầu ra chỉ nhìn một **vùng nhỏ** 3×3 của ảnh, không nhìn cả ảnh | Giữ được quan hệ "pixel cạnh nhau"; ít trọng số |
| **Weight sharing** (Dùng chung trọng số) | **Cùng một kernel** trượt qua mọi vị trí | Một mẫu (cạnh, góc) được nhận ra **ở bất kỳ đâu** trong ảnh; cực ít trọng số |

So sánh số trọng số để biến ảnh 28×28 thành 8 "bản đồ đặc trưng":
- **Lớp Linear** 784 → 784×8: khoảng **4,9 triệu** trọng số.
- **Lớp Conv** 8 kernel 3×3: 8 × 9 + 8 bias = **80** tham số.

### 3.4. Kích thước đầu ra

```text
  n_ra = (n_vào + 2·p − k) / s + 1
```

| Ký hiệu | Ý nghĩa |
|---|---|
| n_vào | Chiều cao (hoặc rộng) của đầu vào |
| k | Kích thước kernel |
| p | Padding |
| s | Stride |

**Tính thử:**
- Ví dụ ở mục 3.2: n = 5, k = 3, p = 0, s = 1 → (5 + 0 − 3)/1 + 1 = **3** ✓.
- MNIST: n = 28, k = 3, **p = 1**, s = 1 → (28 + 2 − 3)/1 + 1 = **28**. Padding 1 giữ nguyên kích thước.

### 3.5. Nhiều kênh

- Một lớp Conv có **nhiều kernel**, mỗi kernel tạo một feature map. 8 kernel → đầu ra có **8 kênh**.
- Đầu vào có nhiều kênh (ảnh màu RGB có 3 kênh, hoặc 8 kênh từ lớp trước), thì mỗi kernel có chiều sâu bằng số kênh vào: kernel 3×3 trên đầu vào 8 kênh thực ra là khối **3×3×8**.
- Số tham số của `nn.Conv2d(kênh_vào, kênh_ra, k)` = kênh_ra × (kênh_vào × k × k) + kênh_ra.

---

## 4. Pooling: thu nhỏ và "bỏ qua chi tiết vị trí"

**Max pooling 2×2:** chia feature map thành các ô 2×2 không chồng nhau, mỗi ô giữ lại **giá trị lớn nhất**.

```text
  Feature map (4×4)                Max pool 2×2 → (2×2)
  ┌─────┬─────┐
  │ 1  3│ 2  0│                    ┌───┬───┐
  │ 5  2│ 1  1│        ───►        │ 5 │ 2 │
  ├─────┼─────┤                    ├───┼───┤
  │ 0  1│ 7  2│                    │ 4 │ 8 │
  │ 4  2│ 3  8│                    └───┴───┘
  └─────┴─────┘
```

Ô trên trái [1, 3, 5, 2] → max = **5**. Ô dưới phải [7, 2, 3, 8] → max = **8**.

**Tác dụng:**
- **Giảm kích thước** một nửa mỗi chiều (28 → 14 → 7): lớp sau tính nhanh hơn, nhìn được vùng rộng hơn.
- **Chịu được dịch chuyển nhỏ:** nếu nét chữ dịch 1 pixel nhưng vẫn nằm trong cùng ô 2×2, giá trị max không đổi. Kết hợp với weight sharing, đây là lý do CNN thắng trong mini-game.
- **Không có tham số** để học.

---

## 5. Kiến trúc CNN điển hình

```text
  Ảnh ──► [Conv → ReLU → Pool] ──► [Conv → ReLU → Pool] ──► ... ──► Flatten ──► [Linear] ──► logits
          └────────────── TRÍCH XUẤT ĐẶC TRƯNG ─────────────┘                    └─ PHÂN LOẠI ─┘
           kích thước ảnh nhỏ dần, số kênh tăng dần                              (như MLP)
```

**Các lớp học được những gì?** Khi người ta vẽ lại các kernel và feature map của CNN đã huấn luyện trên ảnh thật, thấy một quy luật rất rõ:

| Độ sâu | Học được | Ví dụ |
|---|---|---|
| Lớp đầu | Đặc trưng đơn giản | Cạnh ngang, cạnh dọc, đốm màu |
| Lớp giữa | Ghép cạnh thành hình | Góc, đường cong, vòng tròn, hoa văn |
| Lớp sâu | Bộ phận của vật thể | Mắt, bánh xe, chữ cái |
| Lớp cuối | Cả vật thể | Khuôn mặt, ô tô, chữ số "7" |

Giống cách bài 3.2 nói: mỗi lớp **biến đổi dữ liệu** thành một biểu diễn dễ hơn cho lớp sau. Với ảnh, mỗi lớp xây trên "từ vựng hình ảnh" của lớp trước.

---

## 6. Thực hành: CNN trên MNIST

### 6.1. Dữ liệu

```python
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
tf = transforms.ToTensor()                       # ảnh → tensor (1, 28, 28), giá trị 0–1
ds_train = datasets.MNIST("data", train=True, download=True, transform=tf)
ds_test = datasets.MNIST("data", train=False, download=True, transform=tf)
print(len(ds_train), len(ds_test), ds_train[0][0].shape, "nhãn:", ds_train[0][1])

train_loader = DataLoader(ds_train, batch_size=64, shuffle=True)
test_loader = DataLoader(ds_test, batch_size=1000)
```

**Kết quả mẫu:**

```text
60000 10000 torch.Size([1, 28, 28]) nhãn: 5
```

Ảnh có shape **(kênh, cao, rộng) = (1, 28, 28)**. PyTorch luôn đặt **kênh trước**. Một batch có shape (64, 1, 28, 28).

### 6.2. Hai mô hình

```python
mlp = nn.Sequential(
    nn.Flatten(),                                # (n, 1, 28, 28) → (n, 784)
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 10),                          # 10 logits (bài 3.9: không softmax)
)

cnn = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1 kênh vào → 8 feature map, giữ 28×28
    nn.ReLU(),
    nn.MaxPool2d(2),                             # 28×28 → 14×14
    nn.Conv2d(8, 16, kernel_size=3, padding=1),  # 8 → 16 kênh
    nn.ReLU(),
    nn.MaxPool2d(2),                             # 14×14 → 7×7
    nn.Flatten(),                                # 16 × 7 × 7 = 784
    nn.Linear(16 * 7 * 7, 10),
)

for ten, m in [("MLP", mlp), ("CNN", cnn)]:
    print(ten, "tham số:", sum(p.numel() for p in m.parameters()))

x = torch.randn(1, 1, 28, 28)                    # theo dõi shape qua từng lớp
for lop in cnn:
    x = lop(x)
    print(f"{type(lop).__name__:<10} {tuple(x.shape)}")
```

**Kết quả mẫu:**

```text
MLP tham số: 101770
CNN tham số: 9098
Conv2d     (1, 8, 28, 28)
ReLU       (1, 8, 28, 28)
MaxPool2d  (1, 8, 14, 14)
Conv2d     (1, 16, 14, 14)
ReLU       (1, 16, 14, 14)
MaxPool2d  (1, 16, 7, 7)
Flatten    (1, 784)
Linear     (1, 10)
```

**Đếm tham số CNN bằng tay:**
- Conv 1: 8 × (1 × 3 × 3) + 8 = **80**
- Conv 2: 16 × (8 × 3 × 3) + 16 = **1.168**
- Linear: 784 × 10 + 10 = **7.850**
- Tổng: **9.098** ✓, chỉ bằng **9%** số tham số của MLP.

### 6.3. Huấn luyện và thử dịch chuyển

Dùng lại vòng lặp 5 bước của bài 3.9:

```python
def huan_luyen(model, so_epoch=2):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(so_epoch):
        model.train()
        for Xb, yb in train_loader:
            loss = loss_fn(model(Xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()

def accuracy(model, dich=0):
    model.eval(); dung = 0
    with torch.no_grad():
        for Xb, yb in test_loader:
            if dich:
                Xb = torch.roll(Xb, shifts=dich, dims=3)    # dịch ảnh sang phải `dich` pixel
            dung += (model(Xb).argmax(dim=1) == yb).sum().item()
    return dung / len(ds_test)

for ten, m in [("MLP", mlp), ("CNN", cnn)]:
    huan_luyen(m)
    print(ten, [round(accuracy(m, d), 4) for d in [0, 1, 2, 3, 4]])
```

**Kết quả mẫu** (CPU: MLP khoảng 15 giây, CNN khoảng 45 giây; trên GPU nhanh hơn nhiều):

```text
MLP [0.9567, 0.9344, 0.7575, 0.5125, 0.3033]
CNN [0.9794, 0.9682, 0.9199, 0.7434, 0.5294]
```

Đây chính là bảng của mini-game. CNN: **ít tham số hơn 11 lần**, **chính xác hơn**, và **bền hơn** khi ảnh bị dịch.

> `torch.roll` dịch ảnh và đưa phần bị đẩy ra bên phải vòng về bên trái. Vì viền ảnh MNIST toàn màu đen, điều này không ảnh hưởng.

### 6.4. Nhìn vào feature map

```python
import matplotlib.pyplot as plt

anh, nhan = ds_test[0]
with torch.no_grad():
    fmap = torch.relu(cnn[0](anh.unsqueeze(0)))      # đầu ra lớp Conv đầu tiên: (1, 8, 28, 28)

fig, axes = plt.subplots(1, 9, figsize=(18, 2.5))
axes[0].imshow(anh[0], cmap="gray"); axes[0].set_title(f"Ảnh gốc ({nhan})")
for i in range(8):
    axes[i + 1].imshow(fmap[0, i], cmap="viridis"); axes[i + 1].set_title(f"Kernel {i}")
for ax in axes: ax.axis("off")
plt.show()
```

**Bạn sẽ thấy:** mỗi trong 8 feature map làm nổi bật một khía cạnh khác nhau của chữ số: có cái sáng ở cạnh trái của nét, có cái sáng ở cạnh dưới, có cái làm nổi cả nét chữ. Không ai dạy mạng những bộ lọc này. Nó **tự học** được từ dữ liệu.

---

## 7. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Đưa batch ảnh shape (64, 28, 28) vào `Conv2d(1, ...)` | `expected input[1, 64, 28, 28] to have 1 channels, but got 64 channels instead`: PyTorch hiểu nhầm 64 là số kênh | Conv2d cần (n, kênh, cao, rộng); thêm chiều kênh bằng `.unsqueeze(1)` |
| Đặt kênh cuối (n, 28, 28, 3) như NumPy/OpenCV | `expected input[1, 28, 28, 3] to have 3 channels, but got 28 channels instead` | `.permute(0, 3, 1, 2)` để đưa kênh lên trước |
| Tính sai kích thước trước `Flatten → Linear` | `mat1 and mat2 shapes cannot be multiplied` | Dùng công thức mục 3.4, hoặc in shape qua từng lớp như mục 6.2 |
| Nghĩ CNN hoàn toàn bất biến với dịch chuyển | Mô hình vẫn giảm khi vật thể lệch nhiều | Data Augmentation (bài CV2.4) |
| Dùng MLP cho ảnh lớn | Hết bộ nhớ, overfit | Dùng CNN hoặc mô hình có sẵn (Transfer Learning, bài CV2.5) |

---

## 8. Ứng dụng trong thực tế

- **Giao thông:** nhận diện biển số xe ở bãi gửi xe, trạm thu phí: CNN phát hiện vùng biển số rồi đọc từng ký tự (bài CV4.2).
- **Y tế:** phát hiện tổn thương trên ảnh X-quang, ảnh võng mạc. CNN đạt độ chính xác ngang chuyên gia ở một số bài toán hẹp.
- **Bán lẻ, sản xuất:** camera kiểm tra lỗi sản phẩm trên dây chuyền (vết nứt, trầy xước), đếm hàng trên kệ.
- **Không chỉ ảnh:** CNN 1 chiều xử lý tín hiệu âm thanh, điện tâm đồ; CNN 3 chiều xử lý video và ảnh CT.

---

## 9. Tóm tắt

1. MLP với ảnh: quá nhiều tham số, mất quan hệ "pixel cạnh nhau", sụp đổ khi ảnh dịch chuyển.
2. Convolution: trượt kernel nhỏ qua ảnh, nhân rồi cộng → feature map.
3. Hai ý tưởng: kết nối cục bộ + dùng chung trọng số → ít tham số, nhận ra mẫu ở mọi vị trí.
4. Kích thước đầu ra: (n + 2p − k)/s + 1. Padding 1 với kernel 3 giữ nguyên kích thước.
5. Max pooling: giữ max từng ô, giảm kích thước, chịu được dịch chuyển nhỏ.
6. Kiến trúc: [Conv → ReLU → Pool] × vài lần → Flatten → Linear.
7. Lớp đầu học cạnh, lớp sâu học bộ phận và vật thể.

```text
                          CNN
                           │
      ┌────────────────────┼─────────────────────┐
   Convolution          Pooling               Kiến trúc
   kernel 3×3 học được  max 2×2               Conv-ReLU-Pool lặp lại
   cục bộ + dùng chung  giảm kích thước       ảnh nhỏ dần, kênh tăng dần
   (n+2p−k)/s+1         chịu dịch chuyển nhỏ  Flatten → Linear → logits
```

**Học kỹ ở nhánh CV:** Convolution & Pooling chi tiết (CV2.1), LeNet, VGG (CV2.2), ResNet, EfficientNet (CV2.3), Data Augmentation (CV2.4), Transfer Learning (CV2.5).

---

## 10. Bài tập

1. **Tính tay** convolution của ảnh 4×4 với kernel "cạnh ngang" (không padding, stride 1):
```text
  Ảnh                Kernel
  1  1  1  1          1   1   1
  1  1  1  1          0   0   0
  0  0  0  0         −1  −1  −1
  0  0  0  0
```
2. **Tính tay** max pooling 2×2 của ma trận:
```text
  2  8  1  0
  4  6  3  5
  9  1  0  2
  3  7  4  6
```
3. Tính shape đầu ra và số tham số của `nn.Conv2d(3, 32, kernel_size=5, padding=0, stride=1)` với ảnh đầu vào 64×64 màu.
4. Một ảnh màu 32×32 đi qua: `Conv2d(3, 16, 3, padding=1)` → `MaxPool2d(2)` → `Conv2d(16, 32, 3, padding=1)` → `MaxPool2d(2)` → `Flatten`. Shape sau `Flatten` là bao nhiêu? Lớp `Linear` tiếp theo cần `in_features` bằng bao nhiêu?
5. **Thử thách:** sửa CNN ở mục 6.2 thành 3 lớp Conv (8 → 16 → 32 kênh), giữ `MaxPool2d(2)` sau 2 lớp đầu. Tính trước shape trước `Flatten`, huấn luyện 2 epoch, so sánh accuracy và số tham số.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. Feature map 2×2. Mỗi vị trí = (tổng hàng trên) − (tổng hàng dưới) của vùng 3×3:
   - Hàng 0 (vùng ảnh hàng 0–2): 3 − 0 = **3** ở cả hai cột.
   - Hàng 1 (vùng ảnh hàng 1–3): 3 − 0 = **3** ở cả hai cột.
   Kết quả **[[3, 3], [3, 3]]**. Cả hai vị trí theo chiều dọc đều "bắt" được ranh giới sáng–tối nằm giữa hàng 1 và hàng 2.
2. Bốn ô: [2, 8, 4, 6] → **8**; [1, 0, 3, 5] → **5**; [9, 1, 3, 7] → **9**; [0, 2, 4, 6] → **6**. Kết quả **[[8, 5], [9, 6]]**.
3. Kích thước: (64 + 0 − 5)/1 + 1 = **60** → đầu ra (32, 60, 60). Tham số: 32 × (3 × 5 × 5) + 32 = 32 × 75 + 32 = **2.432**.
4. 32×32 → Conv (padding 1): 32×32, 16 kênh → Pool: 16×16 → Conv: 16×16, 32 kênh → Pool: 8×8. Sau Flatten: 32 × 8 × 8 = **2.048**. `Linear` cần `in_features=2048`.
5. Gợi ý:
```python
cnn3 = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 14×14
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 7×7
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),                   # 7×7, 32 kênh
    nn.Flatten(), nn.Linear(32 * 7 * 7, 10),                      # 1568 → 10
)
```
   Số tham số: 80 + 1.168 + (32 × 16 × 9 + 32 = 4.640) + (1.568 × 10 + 10 = 15.690) = **21.578**. Kết quả mẫu: accuracy **98,06%** sau 2 epoch, nhỉnh hơn CNN 2 lớp (97,94%). Để ý: lớp `Linear` cuối giờ chiếm phần lớn tham số. Các kiến trúc hiện đại thường thay Flatten bằng **global average pooling** (lấy trung bình mỗi kênh) để giảm con số này (bài CV2.3).

---

## 11. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Hai vấn đề của MLP với ảnh? | Quá nhiều tham số; mất cấu trúc không gian (không biết pixel nào cạnh nhau). |
| Convolution làm gì? | Trượt kernel nhỏ qua ảnh, tại mỗi vị trí nhân từng phần tử rồi cộng, tạo feature map. |
| Hai ý tưởng cốt lõi của CNN? | Kết nối cục bộ và dùng chung trọng số. |
| Công thức kích thước đầu ra của Conv? | (n + 2p − k)/s + 1. |
| Conv 3×3, padding 1, stride 1 làm gì với kích thước ảnh? | Giữ nguyên. |
| Max pooling 2×2 làm gì? | Giữ giá trị lớn nhất mỗi ô 2×2; giảm kích thước một nửa; không có tham số. |
| Số tham số của `Conv2d(8, 16, 3)`? | 16 × 8 × 3 × 3 + 16 = 1.168. |
| Thứ tự chiều của batch ảnh trong PyTorch? | (batch, kênh, cao, rộng). |
| Lớp đầu và lớp sâu của CNN học gì? | Lớp đầu: cạnh, đốm màu. Lớp sâu: bộ phận, vật thể. |
| CNN có bất biến hoàn toàn với dịch chuyển không? | Không; chịu dịch chuyển nhỏ tốt hơn MLP, cần Data Augmentation để bền hơn. |

**Bài tiếp theo:** 3.11 – Tổng quan RNN/LSTM: khi thứ tự của dữ liệu mang ý nghĩa.
