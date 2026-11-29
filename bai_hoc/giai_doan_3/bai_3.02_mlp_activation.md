# Bài 3.2 – MLP & Activation Function

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *Đố vui trước khi học*

## 🎯 Sau bài này bạn sẽ

- Giải được XOR bằng cách **ghép 3 nơ-ron thành 2 lớp**, và tính tay được kết quả.
- Hiểu cấu trúc **MLP**: lớp vào, lớp ẩn, lớp ra; viết được **shape** của mọi ma trận trọng số.
- Hiểu vì sao **bắt buộc** phải có hàm kích hoạt phi tuyến, chứng minh được bằng ví dụ số.
- Biết 5 hàm kích hoạt quan trọng (Step, Sigmoid, Tanh, ReLU, Leaky ReLU) và **Softmax**, tính tay được.
- Chọn đúng hàm kích hoạt cho lớp ra theo từng loại bài toán.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 4 (giải XOR, cấu trúc MLP, vì sao cần phi tuyến).
- **Buổi 2:** Mục 5 → 11 (các hàm kích hoạt, softmax, MLP trên dữ liệu hai mặt trăng, bài tập).

---

## 1. Đố vui trước khi học 🤔

Bài 3.1 kết thúc bằng một thất bại: **không có đường thẳng nào** tách được XOR.

```text
  x₂ ▲
   1 ┤  ■(0,1)        ●(1,1)       ■ = lớp 1
     │                             ● = lớp 0
   0 ┤  ●(0,0)        ■(1,0)
     └──┬──────────────┬──────► x₁
        0              1
```

**Câu hỏi:** Nếu được vẽ **hai** đường thẳng, bạn có tách được không? Cần mấy Perceptron để làm việc đó?

Dừng lại 2 phút, vẽ ra giấy rồi mới đọc tiếp.

### Đáp án

Được! Vẽ hai đường chéo song song, kẹp hai điểm ■ vào giữa:

```text
  x₂ ▲
   1 ┤  ■    ╲        ●
     │  ╲     ╲            Đường 1 (OR):    ở trên đường này nếu x₁ + x₂ ≥ 1
     │   ╲     ╲           Đường 2 (NAND):  ở dưới đường này nếu x₁ + x₂ ≤ 1,5
     │    ╲     ╲
   0 ┤  ●  ╲      ■        Vùng lớp 1 = nằm GIỮA hai đường
     └──┬───────────┬──► x₁
```

- Nơ-ron 1 (h₁) trả lời: "Có ít nhất một đầu vào bằng 1 không?" → đây là **OR**.
- Nơ-ron 2 (h₂) trả lời: "Có phải **không** cả hai cùng bằng 1?" → đây là **NAND**.
- Nơ-ron 3 kết luận: "h₁ **và** h₂ đều đúng?" → đây là **AND**.

**XOR = AND(OR, NAND).** Cần 3 Perceptron, xếp thành **2 lớp**. Đây là một **mạng nơ-ron nhiều lớp**.

---

## 2. Giải XOR bằng tay

### 2.1. Trọng số chọn sẵn

Dùng các Perceptron từ bài 3.1 (quy ước `z ≥ 0 → 1`):

| Nơ-ron | Vai trò | Trọng số | Bias |
|---|---|---|---|
| h₁ | OR | [1, 1] | −1 |
| h₂ | NAND | [−1, −1] | 1,5 |
| out | AND của h₁, h₂ | [1, 1] | −1,5 |

### 2.2. Tính tay cả 4 mẫu

| x₁ | x₂ | z₁ = x₁ + x₂ − 1 | h₁ | z₂ = −x₁ − x₂ + 1,5 | h₂ | z_out = h₁ + h₂ − 1,5 | ŷ | XOR thật |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | −1 | 0 | 1,5 | 1 | −0,5 | 0 | 0 ✓ |
| 0 | 1 | 0 | 1 | 0,5 | 1 | 0,5 | 1 | 1 ✓ |
| 1 | 0 | 0 | 1 | 0,5 | 1 | 0,5 | 1 | 1 ✓ |
| 1 | 1 | 1 | 1 | −0,5 | 0 | −0,5 | 0 | 0 ✓ |

Đúng cả 4! Để ý cột (h₁, h₂): lớp ẩn đã **biến đổi dữ liệu** sang một "không gian mới":

```text
  Không gian gốc (x₁, x₂)         Không gian ẩn (h₁, h₂)
  (0,0) → lớp 0                   (0,1) → lớp 0
  (0,1) → lớp 1      ──────►      (1,1) → lớp 1    ← hai điểm lớp 1 dồn về MỘT chỗ
  (1,0) → lớp 1                   (1,1) → lớp 1
  (1,1) → lớp 0                   (1,0) → lớp 0
```

Trong không gian mới, lớp 1 chỉ còn một điểm (1, 1), và **một đường thẳng** tách được nó. Đây là ý tưởng cốt lõi của Deep Learning: **các lớp ẩn tự biến đổi dữ liệu để bài toán trở nên dễ**.

### 2.3. Code: viết bằng phép nhân ma trận

```python
import numpy as np

def step(z):
    return np.where(z >= 0, 1, 0)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)   # 4 mẫu, mỗi hàng 1 mẫu

W1 = np.array([[1, -1],          # cột 0: trọng số của h1 (OR); cột 1: của h2 (NAND)
               [1, -1]], dtype=float)
b1 = np.array([-1, 1.5])
W2 = np.array([[1],              # trọng số của nơ-ron ra (AND)
               [1]], dtype=float)
b2 = np.array([-1.5])

Z1 = X @ W1 + b1                 # lớp ẩn: tính cả 4 mẫu, cả 2 nơ-ron cùng lúc
H = step(Z1)
Z2 = H @ W2 + b2                 # lớp ra
print(Z1); print(H); print(step(Z2).ravel())
```

**Kết quả mẫu:**

```text
[[-1.   1.5]
 [ 0.   0.5]
 [ 0.   0.5]
 [ 1.  -0.5]]
[[0 1]
 [1 1]
 [1 1]
 [1 0]]
[0 1 1 0]
```

Khớp với bảng tính tay. Cả mạng chỉ là **hai phép nhân ma trận**, mỗi phép theo sau bởi một hàm đơn giản. Đây chính là điều bài 1.8 đã nói: "mạng nơ-ron là chuỗi các phép nhân ma trận xen kẽ với vài hàm đơn giản".

---

## 3. Cấu trúc MLP

### 3.1. Khái niệm

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| MLP (Multi-Layer Perceptron) | Mạng nơ-ron nhiều lớp | Nhiều lớp nơ-ron xếp nối tiếp, đầu ra lớp này là đầu vào lớp sau | Mạng giải XOR ở mục 2 |
| Input layer | Lớp vào | Chỉ chứa dữ liệu, không tính toán gì | 2 ô: x₁, x₂ |
| Hidden layer | Lớp ẩn | Các lớp ở giữa, biến đổi dữ liệu | h₁, h₂ |
| Output layer | Lớp ra | Lớp cuối, cho ra dự đoán | Nơ-ron "out" |
| Activation function | Hàm kích hoạt | Hàm áp lên z của mỗi nơ-ron | Step, ReLU, Sigmoid... |
| Fully connected (Dense) | Kết nối đầy đủ | Mỗi nơ-ron nối với **mọi** nơ-ron lớp trước | Mỗi h nối với cả x₁ và x₂ |
| Deep | Sâu | Có nhiều lớp ẩn | Mạng 3 lớp ẩn trở lên |

```text
   Lớp vào      Lớp ẩn 1      Lớp ẩn 2      Lớp ra
   (4 ô)        (5 nơ-ron)    (3 nơ-ron)    (2 nơ-ron)

    x₁ ─┐       ○             ○
    x₂ ─┼────►  ○  ─────────► ○  ─────────►  ○  → lớp A
    x₃ ─┤       ○             ○              ○  → lớp B
    x₄ ─┘       ○
                ○
   Kiến trúc này viết gọn là: 4 – 5 – 3 – 2
```

> Lưu ý cách đếm: mạng trên thường được gọi là "mạng **3 lớp**" (2 lớp ẩn + 1 lớp ra). Lớp vào **không được đếm** vì nó không có trọng số.

### 3.2. Shape của ma trận trọng số

Quy ước dùng trong cả giai đoạn này (giống PyTorch khi viết `X @ W`): **mỗi hàng của X là một mẫu**.

```text
  X        @    W           +   b        =   Z
 (n, vào)      (vào, ra)       (ra,)        (n, ra)
```

| Ký hiệu | Ý nghĩa |
|---|---|
| n | Số mẫu trong một lượt tính (batch, bài 3.6) |
| vào | Số nơ-ron của lớp trước (hoặc số đặc trưng) |
| ra | Số nơ-ron của lớp này |

Với mạng 4 – 5 – 3 – 2:

| Lớp | W | b | Số tham số |
|---|---|---|---|
| Ẩn 1 | (4, 5) | (5,) | 4×5 + 5 = **25** |
| Ẩn 2 | (5, 3) | (3,) | 5×3 + 3 = **18** |
| Ra | (3, 2) | (2,) | 3×2 + 2 = **8** |
| **Tổng** | | | **51** |

**Mẹo nhớ:** W của một lớp có shape **(số nơ-ron lớp trước, số nơ-ron lớp này)**. Số tham số của một lớp = `vào × ra + ra`.

> Khi gặp lỗi shape (bài 1.8 đã cảnh báo), việc đầu tiên luôn là **in `.shape` của X và W**, rồi đối chiếu với bảng trên.

---

## 4. Vì sao bắt buộc phải có hàm phi tuyến?

### 4.1. Thí nghiệm: bỏ hàm kích hoạt đi

Giả sử ta bỏ hàm `step` ở lớp ẩn, tức là h = z (hàm **tuyến tính**, "identity"). Để dễ nhìn, bỏ luôn bias.

```python
A = np.array([[1, 2], [3, -1]])     # W1: lớp ẩn 2 nơ-ron
B = np.array([[2], [-1]])           # W2: lớp ra 1 nơ-ron
x = np.array([1., 2.])

print(x @ A)              # đầu ra lớp ẩn
print((x @ A) @ B)        # đi qua 2 lớp
print(A @ B)              # gộp 2 ma trận thành 1
print(x @ (A @ B))        # đi qua 1 lớp "gộp"
```

**Kết quả mẫu:**

```text
[7. 0.]
[14.]
[[0]
 [7]]
[14.]
```

**Đọc kết quả:** hai lớp tuyến tính `(x @ A) @ B` cho đúng bằng **một** lớp tuyến tính `x @ (A @ B)` với ma trận gộp `A @ B`. Chồng 10 hay 100 lớp tuyến tính cũng vậy, cuối cùng vẫn chỉ là **một đường thẳng**. Mạng "sâu" mà không có hàm phi tuyến thì không mạnh hơn Logistic Regression.

```text
  Lớp tuyến tính + Lớp tuyến tính = Lớp tuyến tính       (vô ích)
  Lớp tuyến tính + PHI TUYẾN + Lớp tuyến tính = bẻ cong được ranh giới
```

### 4.2. Ví von

Một tờ giấy phẳng: kéo, xoay, co giãn bao nhiêu lần (phép biến đổi tuyến tính) thì vẫn là tờ giấy phẳng. Muốn tạo hình con hạc, bạn phải **gấp** nó. Hàm kích hoạt phi tuyến chính là **nếp gấp**. Càng nhiều lớp, càng nhiều nếp gấp, hình tạo ra càng phức tạp.

---

## 5. Các hàm kích hoạt

### 5.1. Bảng tổng hợp

| Hàm | Công thức | Khoảng đầu ra | Dùng ở đâu |
|---|---|---|---|
| Step (Bậc thang) | 1 nếu z ≥ 0, ngược lại 0 | {0, 1} | Chỉ dùng trong Perceptron cổ điển |
| Sigmoid | 1 / (1 + e^(−z)) | (0, 1) | Lớp ra của bài toán **nhị phân** |
| Tanh | (e^z − e^(−z)) / (e^z + e^(−z)) | (−1, 1) | Lớp ẩn (mạng cũ), trong RNN/LSTM (bài 3.11) |
| ReLU | max(0, z) | [0, +∞) | **Lớp ẩn, mặc định** cho hầu hết mạng hiện nay |
| Leaky ReLU | z nếu z > 0, ngược lại 0,01·z | (−∞, +∞) | Lớp ẩn, khi ReLU bị "chết" (mục 5.3) |

### 5.2. Tính thử

```python
def sigmoid(z):    return 1 / (1 + np.exp(-z))
def relu(z):       return np.maximum(0, z)
def leaky_relu(z): return np.where(z > 0, z, 0.01 * z)

z = np.array([-2, -1, 0, 1, 2.])
print("sigmoid   ", sigmoid(z).round(3))
print("tanh      ", np.tanh(z).round(3))
print("relu      ", relu(z))
print("leaky_relu", leaky_relu(z))
```

**Kết quả mẫu:**

```text
sigmoid    [0.119 0.269 0.5   0.731 0.881]
tanh       [-0.964 -0.762  0.     0.762  0.964]
relu       [0. 0. 0. 1. 2.]
leaky_relu [-0.02 -0.01  0.    1.    2.  ]
```

```text
 Sigmoid              Tanh                 ReLU                Leaky ReLU
 1 ┤      ____        1 ┤      ____        │        ╱          │        ╱
   │    ╱               │    ╱             │       ╱           │       ╱
0.5┤   ╱              0 ┤───╱─────         │      ╱            │      ╱
   │ ╱                  │  ╱               │     ╱             │     ╱
 0 ┤‾‾                −1┤‾‾                └────┘─────►      ──‾‾‾‾┘─────►
   └──────► z           └──────► z         0    z            (dốc 0,01)
```

Code vẽ các đồ thị này:

```python
import matplotlib.pyplot as plt

z = np.linspace(-5, 5, 200)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, (ten, f) in zip(axes, [("Sigmoid", sigmoid), ("Tanh", np.tanh),
                               ("ReLU", relu), ("Leaky ReLU (0,1 cho dễ nhìn)",
                                                lambda t: np.where(t > 0, t, 0.1 * t))]):
    ax.plot(z, f(z)); ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.set_title(ten)
plt.show()
```

### 5.3. Đạo hàm: vì sao ReLU thắng?

Mạng nơ-ron học bằng **gradient** (bài 1.9). Khi lan truyền ngược (bài 3.4), gradient sẽ **nhân với đạo hàm của hàm kích hoạt** ở mỗi lớp. Vì vậy đạo hàm này rất quan trọng.

| Hàm | Đạo hàm | Tại z = 0 | Tại z = ±2 | Vấn đề |
|---|---|---|---|---|
| Step | 0 ở mọi nơi (trừ z = 0) | không xác định | 0 | **Không học được bằng gradient**: gradient luôn bằng 0 |
| Sigmoid | σ(z)·(1 − σ(z)) | **0,25** (lớn nhất) | 0,105 | Đạo hàm tối đa chỉ 0,25; nhân qua nhiều lớp thì gradient teo dần |
| Tanh | 1 − tanh²(z) | **1** | 0,071 | Tốt hơn sigmoid, nhưng vẫn gần 0 khi \|z\| lớn |
| ReLU | 1 nếu z > 0, ngược lại 0 | (quy ước 0) | 1 hoặc 0 | z < 0 thì gradient = 0, nơ-ron có thể "chết" |
| Leaky ReLU | 1 nếu z > 0, ngược lại 0,01 | | 1 hoặc 0,01 | Ít khi dùng hơn ReLU |

**Tính thử đạo hàm sigmoid tại z = 0:** σ(0) = 0,5 → 0,5 × (1 − 0,5) = **0,25**.

**Hai bài học lớn:**
1. **Step không dùng được trong mạng hiện đại**: gradient bằng 0 thì Gradient Descent không biết đi hướng nào. Đó là lý do ở mục 2 ta phải **chọn tay** trọng số giải XOR. Từ bài 3.3, ta thay step bằng các hàm **mượt**.
2. **ReLU** có đạo hàm bằng 1 ở phía dương, gradient đi qua nhiều lớp **không bị teo**. Lại tính rất nhanh (chỉ là so sánh với 0). Vì vậy ReLU là **mặc định cho lớp ẩn**. Hiện tượng gradient teo dần (vanishing gradient) sẽ được tính bằng số ở bài 3.4.

> **"Dying ReLU" (ReLU chết):** nếu một nơ-ron ReLU luôn nhận z < 0 với mọi mẫu, đầu ra và gradient của nó luôn bằng 0, nó không bao giờ học lại được. Thường xảy ra khi learning rate quá lớn (bài 3.5). Leaky ReLU giữ một chút gradient (0,01) để tránh chuyện này.

---

## 6. Softmax: lớp ra cho bài toán nhiều lớp

### 6.1. Vấn đề

Phân loại ảnh chữ số 0–9 (Project 2) cần **10 xác suất**, mỗi chữ số một xác suất, **cộng lại bằng 1**. Sigmoid cho từng nơ-ron riêng lẻ không đảm bảo tổng bằng 1. Bài 2.4 đã hẹn: phiên bản nhiều lớp của sigmoid là **softmax**.

### 6.2. Công thức

```text
                    e^(zᵢ)
  softmax(z)ᵢ = ─────────────
                 Σⱼ e^(zⱼ)
```

| Ký hiệu | Ý nghĩa |
|---|---|
| z | Vector điểm thô của lớp ra, mỗi lớp một số. Còn gọi là **logits** |
| zᵢ | Điểm thô của lớp thứ i |
| e^(zᵢ) | Biến điểm thành số dương (điểm cao → số rất lớn) |
| Σⱼ e^(zⱼ) | Tổng của tất cả, dùng để chia cho tổng bằng 1 |

### 6.3. Tính tay

Mô hình đọc một bình luận và cho điểm thô 3 lớp **[tích cực, trung lập, tiêu cực] = [2,0; 1,0; 0,1]**.

| Lớp | z | e^z | Xác suất = e^z / 11,213 |
|---|---|---|---|
| Tích cực | 2,0 | 7,389 | **0,659** |
| Trung lập | 1,0 | 2,718 | **0,242** |
| Tiêu cực | 0,1 | 1,105 | **0,099** |
| Tổng | | 11,213 | **1,000** |

- Thứ tự giữ nguyên: điểm thô cao nhất → xác suất cao nhất.
- Chênh lệch bị **phóng đại**: z chỉ hơn nhau 1 đơn vị (2 so với 1), nhưng xác suất gấp e ≈ 2,7 lần (0,659 so với 0,242). Đó là ý nghĩa của "soft**max**": gần như chọn cái lớn nhất, nhưng vẫn "mềm".

### 6.4. Code và bẫy tràn số

```python
def softmax(z):
    z_on_dinh = z - np.max(z, axis=-1, keepdims=True)   # trừ max để tránh e^1000 bị tràn số
    e = np.exp(z_on_dinh)
    return e / e.sum(axis=-1, keepdims=True)

print(softmax(np.array([2.0, 1.0, 0.1])).round(3))

z_lon = np.array([1000., 999., 998.])
print(np.exp(z_lon) / np.exp(z_lon).sum())     # cách "ngây thơ": tràn số
print(softmax(z_lon).round(3))                  # cách ổn định
```

**Kết quả mẫu** (cách ngây thơ có kèm cảnh báo `overflow`):

```text
[0.659 0.242 0.099]
[nan nan nan]
[0.665 0.245 0.09 ]
```

**Vì sao trừ max vẫn đúng?** Trừ cùng một số c khỏi mọi zᵢ thì cả tử và mẫu cùng nhân với e^(−c), triệt tiêu nhau. Kết quả không đổi, nhưng số mũ lớn nhất giờ là 0, không bao giờ tràn.

### 6.5. Từ xác suất đến quyết định: argmax

```python
logits = np.array([[2.0, 1.0, 0.1],      # bình luận 1
                   [0.5, 2.5, 0.0]])     # bình luận 2
p = softmax(logits)
print(p.round(3))
print(p.argmax(axis=1))                  # chọn lớp có xác suất cao nhất cho mỗi hàng (bài 1.3)
```

**Kết quả mẫu:**

```text
[[0.659 0.242 0.099]
 [0.111 0.821 0.067]]
[0 1]
```

Bình luận 1 → lớp 0 (tích cực). Bình luận 2 → lớp 1 (trung lập). Mỗi hàng cộng lại bằng 1.

> **Softmax 2 lớp = sigmoid.** Thử `softmax([3, 0])` → [0,953; 0,047], và `sigmoid(3)` = 0,953. Vì vậy bài toán nhị phân dùng 1 nơ-ron + sigmoid, hay 2 nơ-ron + softmax đều được.

---

## 7. Chọn hàm kích hoạt cho lớp ra

| Bài toán | Số nơ-ron lớp ra | Hàm kích hoạt lớp ra | Ví dụ |
|---|---|---|---|
| Hồi quy | 1 (hoặc số giá trị cần đoán) | **Không có** (tuyến tính) | Giá nhà |
| Phân loại nhị phân | 1 | **Sigmoid** | Email spam / không spam |
| Phân loại nhiều lớp (mỗi mẫu 1 lớp) | Số lớp | **Softmax** | Chữ số 0–9 |
| Đa nhãn (mỗi mẫu nhiều nhãn) | Số nhãn | **Sigmoid** cho từng nơ-ron | Ảnh có cả "chó" và "mèo" |

**Lớp ẩn:** cứ bắt đầu bằng **ReLU**.

> ⚠️ Hồi quy giá nhà mà đặt sigmoid ở lớp ra thì mô hình chỉ đoán được giá trong (0, 1). Đây là lỗi rất hay gặp.

---

## 8. MLP trên dữ liệu thật: hai mặt trăng

Bài 3.1 (bài tập 4): Perceptron chỉ đạt khoảng 84% trên dữ liệu hai mặt trăng. Giờ thử MLP. Scikit-learn có sẵn `MLPClassifier`. Ta dùng nó để **xem kết quả trước**. Từ bài 3.3 trở đi, ta sẽ tự viết mọi thứ bên trong.

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

for kich_hoat, an in [("identity", (32,)), ("relu", (4,)), ("relu", (32,)), ("relu", (32, 32))]:
    mh = MLPClassifier(hidden_layer_sizes=an, activation=kich_hoat,
                       max_iter=3000, random_state=0).fit(Xtr, ytr)
    so_tham_so = sum(W.size for W in mh.coefs_) + sum(b.size for b in mh.intercepts_)
    print(f"{kich_hoat:>8} {str(an):>8} | tham số: {so_tham_so:>4} | test: {mh.score(Xte, yte):.2f}")

print([W.shape for W in mh.coefs_])      # shape các ma trận trọng số của mạng cuối
```

**Kết quả mẫu:**

```text
identity    (32,) | tham số:  129 | test: 0.86
    relu     (4,) | tham số:   17 | test: 0.85
    relu    (32,) | tham số:  129 | test: 0.97
    relu (32, 32) | tham số: 1185 | test: 0.98
[(2, 32), (32, 32), (32, 1)]
```

**Đọc kết quả:**
- **identity** (không phi tuyến): 32 nơ-ron vẫn chỉ được 86%, bằng một đường thẳng. Đúng như mục 4 đã chứng minh.
- **ReLU, 32 nơ-ron:** nhảy lên 97%. Ranh giới đã **cong** được.
- **ReLU, 4 nơ-ron:** chỉ 85%. Về lý thuyết 4 nơ-ron đủ để uốn cong, nhưng mạng quá nhỏ rất dễ **kẹt** ở một lời giải kém trong quá trình học. Mạng rộng hơn dễ huấn luyện hơn (bài 3.5 sẽ nói thêm về quá trình tối ưu).
- **Đếm tham số:** mạng 2 – 32 – 32 – 1 có (2×32 + 32) + (32×32 + 32) + (32×1 + 1) = 96 + 1056 + 33 = **1185**. Khớp với code.
- Lớp ra có **1 nơ-ron**: `MLPClassifier` tự dùng sigmoid cho bài toán nhị phân, đúng như bảng ở mục 7.

Vẽ ranh giới quyết định để thấy tận mắt:

```python
import matplotlib.pyplot as plt

xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
luoi = np.c_[xx.ravel(), yy.ravel()]                 # mọi điểm trên lưới
zz = mh.predict(luoi).reshape(xx.shape)              # dự đoán cho từng điểm
plt.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm") # tô màu hai vùng
plt.scatter(Xte[:, 0], Xte[:, 1], c=yte, cmap="coolwarm", edgecolor="k")
plt.title("MLP (32, 32) ReLU: ranh giới cong")
plt.show()
```

**Bạn sẽ thấy:** một đường biên uốn lượn theo hình hai mặt trăng, không còn là đường thẳng.

> **Định lý xấp xỉ vạn năng (Universal Approximation Theorem):** một MLP chỉ với **một lớp ẩn**, nếu đủ nhiều nơ-ron và có hàm kích hoạt phi tuyến, có thể xấp xỉ gần đúng **bất kỳ** hàm liên tục nào. Định lý nói mạng *có khả năng* biểu diễn, nhưng không nói *học có dễ hay không*. Trong thực tế, mạng **sâu** (nhiều lớp) thường học hiệu quả hơn mạng chỉ có một lớp rất rộng.

---

## 9. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên hàm kích hoạt ở lớp ẩn | Mạng sâu mà kết quả chỉ bằng Logistic Regression | Thêm ReLU sau mỗi lớp ẩn |
| Đặt sigmoid/ReLU ở lớp ra của bài toán hồi quy | Dự đoán bị kẹt trong (0, 1) hoặc không bao giờ âm | Lớp ra hồi quy: không dùng hàm kích hoạt |
| Sai shape của W | `ValueError: shapes (4,2) and (3,5) not aligned` | W có shape (lớp trước, lớp này); in `.shape` để đối chiếu |
| Tự viết softmax không trừ max | Ra `nan` với logits lớn | Trừ `np.max(z)` trước khi lấy mũ |
| Dùng softmax cho bài toán đa nhãn | Ảnh có cả chó và mèo nhưng xác suất bị "chia nhau" | Đa nhãn: sigmoid riêng cho từng nhãn |
| Tưởng càng nhiều lớp càng tốt | Mạng rất sâu học chậm hoặc không học | Bắt đầu nhỏ (1–2 lớp ẩn), tăng dần khi cần |

---

## 10. Ứng dụng trong thực tế

- **Tài chính:** MLP chấm điểm tín dụng kết hợp nhiều đặc trưng phi tuyến (tuổi × thu nhập × thời hạn vay), những tổ hợp mà một đường thẳng không mô tả được. (Với dữ liệu bảng, Gradient Boosting thường vẫn mạnh hơn, Project 2 sẽ kiểm chứng.)
- **Gợi ý món ăn:** lớp ra softmax trên hàng nghìn món, chọn ra món có xác suất cao nhất để gợi ý.
- **Y tế:** chẩn đoán từ ảnh X-quang đa nhãn (một ảnh có thể có nhiều bệnh), lớp ra dùng sigmoid cho từng bệnh.

---

## 11. Tóm tắt

1. XOR = AND(OR, NAND): cần 2 lớp, 3 nơ-ron.
2. Lớp ẩn **biến đổi dữ liệu** sang không gian mới, nơi bài toán dễ hơn.
3. Mỗi lớp: `Z = X @ W + b`, rồi `H = f(Z)`. W có shape (lớp trước, lớp này).
4. Không có hàm phi tuyến → nhiều lớp cũng chỉ bằng một lớp tuyến tính.
5. Lớp ẩn: dùng ReLU. Step không dùng được vì gradient bằng 0.
6. Softmax biến logits thành xác suất cộng lại bằng 1; luôn trừ max để tránh tràn số.
7. Lớp ra: hồi quy → không có hàm kích hoạt; nhị phân → sigmoid; nhiều lớp → softmax.

```text
                         MLP
                          │
       ┌──────────────────┼──────────────────────┐
    Cấu trúc          Hàm kích hoạt            Lớp ra
    vào–ẩn–ra         phi tuyến = "nếp gấp"    hồi quy: không có
    Z = X@W + b       ẩn: ReLU (mặc định)      nhị phân: sigmoid
    W: (trước, này)   sigmoid/tanh: dễ teo     nhiều lớp: softmax
                      step: gradient = 0       (trừ max!)
```

---

## 12. Bài tập

1. **Tính tay** số tham số của mạng 784 – 128 – 64 – 10 (mạng bạn sẽ dùng ở Project 2). Viết shape của từng W và b.
2. **Tính tay** softmax của z = [1, 1, 1] và z = [0, 0, 5]. Nhận xét.
3. Chọn số nơ-ron lớp ra và hàm kích hoạt lớp ra cho từng bài toán:
   - (a) Dự đoán nhiệt độ ngày mai.
   - (b) Phân loại bình luận thành 5 mức sao.
   - (c) Gắn thẻ cho bài báo (một bài có thể vừa "kinh tế" vừa "chính trị"), có 20 thẻ.
   - (d) Dự đoán khách hàng có rời bỏ dịch vụ không.
4. Ở mục 2, giữ nguyên lớp ẩn và chỉ đổi lớp ra. Hãy tìm W2, b2 để mạng tính **XNOR** (đảo của XOR: ra 1 khi hai đầu vào giống nhau).
5. **Thử thách:** dùng `MLPClassifier` trên dữ liệu `make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=0)` (hai vòng tròn lồng nhau). So sánh `activation="identity"` và `activation="relu"` với `hidden_layer_sizes=(16,)`. Vẽ ranh giới quyết định của cả hai.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. | Lớp | W | b | Tham số |
   |---|---|---|---|
   | Ẩn 1 | (784, 128) | (128,) | 784×128 + 128 = 100.480 |
   | Ẩn 2 | (128, 64) | (64,) | 128×64 + 64 = 8.256 |
   | Ra | (64, 10) | (10,) | 64×10 + 10 = 650 |
   | **Tổng** | | | **109.386** |

   Gần 92% tham số nằm ở lớp đầu tiên, vì ảnh có tới 784 pixel. Bài 3.10 sẽ cho thấy CNN giảm con số này thế nào.
2. z = [1, 1, 1]: mọi e^z bằng nhau → **[1/3; 1/3; 1/3]** ≈ [0,333; 0,333; 0,333]. Điểm bằng nhau thì xác suất chia đều.
   z = [0, 0, 5]: e^z = [1; 1; 148,41], tổng 150,41 → **[0,007; 0,007; 0,987]**. Chênh 5 đơn vị đã đủ làm mô hình "gần như chắc chắn".
3. (a) 1 nơ-ron, không có hàm kích hoạt. (b) 5 nơ-ron, softmax (hoặc coi là hồi quy 1 nơ-ron nếu muốn giữ thứ tự sao, nhưng cách phổ biến là phân loại). (c) 20 nơ-ron, sigmoid cho từng nơ-ron (đa nhãn). (d) 1 nơ-ron, sigmoid.
4. Trong không gian ẩn, XNOR = 1 ở các điểm (h₁, h₂) = (0, 1) và (1, 0); XNOR = 0 ở (1, 1). Cần một nơ-ron ra 1 khi h₁ + h₂ ≤ 1, tức **NAND của h₁, h₂**: **W2 = [[−1], [−1]], b2 = [1,5]**. Kiểm tra: (0,1) → −1 + 1,5 = 0,5 → 1 ✓; (1,1) → −2 + 1,5 = −0,5 → 0 ✓; (1,0) → 0,5 → 1 ✓.
5. Code:
```python
from sklearn.datasets import make_circles
X, y = make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
for kh in ["identity", "relu"]:
    mh = MLPClassifier(hidden_layer_sizes=(16,), activation=kh, max_iter=3000, random_state=0).fit(Xtr, ytr)
    print(kh, round(mh.score(Xte, yte), 2))
# vẽ ranh giới: dùng lại đoạn code meshgrid ở mục 8, đổi khoảng lưới thành np.linspace(-1.5, 1.5, 300)
```
   Kết quả mẫu: **identity 0,41**, **relu 0,98**. Identity còn tệ hơn đoán bừa (50%): vòng trong bị bao kín bởi vòng ngoài, **không đường thẳng nào** tách được. ReLU đạt 98%, ranh giới là một đa giác gần tròn bao quanh vòng trong. (Kết quả có thể lệch một chút tùy phiên bản thư viện.)

---

## 13. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| XOR được tạo từ các cổng nào? | XOR = AND(OR, NAND), cần 2 lớp nơ-ron. |
| Lớp ẩn làm gì? | Biến đổi dữ liệu sang không gian mới, nơi bài toán dễ tách hơn. |
| Shape của W trong một lớp (khi viết X @ W)? | (số nơ-ron lớp trước, số nơ-ron lớp này). |
| Số tham số của lớp Dense vào = 10, ra = 5? | 10×5 + 5 = 55. |
| Vì sao cần hàm kích hoạt phi tuyến? | Nhiều lớp tuyến tính gộp lại chỉ bằng 1 lớp tuyến tính. |
| Vì sao không dùng step trong mạng hiện đại? | Đạo hàm bằng 0, Gradient Descent không học được. |
| Đạo hàm lớn nhất của sigmoid? | 0,25 (tại z = 0). |
| Hàm kích hoạt mặc định cho lớp ẩn? | ReLU = max(0, z). |
| Softmax dùng để làm gì? Mẹo khi tự viết? | Biến logits thành xác suất cộng bằng 1; trừ max trước khi lấy mũ. |
| Lớp ra cho hồi quy / nhị phân / nhiều lớp? | Không có hàm / sigmoid / softmax. |

**Bài tiếp theo:** 3.3 – Forward Propagation bằng ví dụ số: đi từng bước một qua mạng nơ-ron.
