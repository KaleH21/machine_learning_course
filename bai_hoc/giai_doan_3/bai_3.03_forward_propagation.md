# Bài 3.3 – Forward Propagation bằng ví dụ số

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *Mini-game đoán kết quả*

## 🎯 Sau bài này bạn sẽ

- Tính tay **forward propagation** qua một mạng 2–2–1, từng nơ-ron một, đến tận loss.
- Viết lại các phép tính đó dưới dạng **ma trận**, tính cả một batch trong một dòng code.
- Theo dõi được **shape** của dữ liệu khi đi qua từng lớp.
- Bắt đầu thư viện tự viết **`mini_nn`**: hàm `khoi_tao()` và `forward()` có lưu **cache**. Thư viện này sẽ lớn dần đến bài 3.7.

> ⚠️ **Ghi nhớ bộ số của bài này.** Bài 3.4 (Backpropagation) dùng **đúng mạng này, đúng các con số này**. Bạn nên chép bảng kết quả ở mục 3.5 ra giấy.

---

## 1. Mini-game: đoán trước, tính sau 🎲

Một ngân hàng có mạng nơ-ron nhỏ dự đoán **khả năng vỡ nợ**. Có một khách hàng mới với 2 đặc trưng (đã chuẩn hóa như bài 1.11):

- x₁ = 1,0: tỉ lệ nợ/thu nhập **cao hơn trung bình** 1 độ lệch chuẩn.
- x₂ = 0,5: số lần trễ hạn **hơi cao hơn** trung bình.

Thực tế, khách này **đã vỡ nợ** (y = 1).

```text
       Lớp vào        Lớp ẩn (ReLU)         Lớp ra (Sigmoid)

                  0,5
        x₁ ─────────────► (h₁) ──── 0,6 ────┐
         ╲       ╱  −0,3                     ▼
          ╲ 0,2 ╱                          (out) ──► p = ?
          ╱    ╲                             ▲
         ╱      ╲  0,8                       │
        x₂ ─────────────► (h₂) ──── −0,4 ───┘

        bias: h₁ = 0,1   h₂ = 0,1   out = 0,05
```

**Đoán nhanh trong 30 giây, chưa cần tính:** mạng sẽ cho xác suất vỡ nợ khoảng bao nhiêu?

- (A) Dưới 30%
- (B) Khoảng 40–50%
- (C) Khoảng 55–65%
- (D) Trên 80%

Ghi đáp án ra giấy. Mục 3 sẽ tính để kiểm tra.

---

## 2. Forward propagation là gì?

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Forward propagation (forward pass) | Lan truyền xuôi | Đưa dữ liệu đi từ lớp vào qua từng lớp đến lớp ra để có dự đoán | Tính p cho khách hàng ở mục 1 |
| Pre-activation (z) | Giá trị trước kích hoạt | z = w·x + b của một nơ-ron, trước khi qua hàm kích hoạt | z₁ = 0,7 |
| Activation (a, h) | Giá trị kích hoạt | Đầu ra của nơ-ron sau khi qua hàm kích hoạt | h₁ = ReLU(0,7) = 0,7 |
| Logit | Điểm thô | z của lớp ra, trước sigmoid/softmax | z_out = 0,39 |
| Cache | Bộ nhớ đệm | Các giá trị z, a lưu lại khi forward để dùng cho backward | Lưu z₁, h, z₂ |

**Ví von:** forward propagation giống một **dây chuyền nhà máy**. Nguyên liệu (x) đi qua trạm 1 (lớp ẩn), mỗi công nhân (nơ-ron) pha trộn nguyên liệu theo công thức riêng (trọng số), rồi lọc bỏ phần âm (ReLU). Bán thành phẩm (h) đi tiếp vào trạm cuối, ra sản phẩm (p). Cuối dây chuyền có người kiểm tra chất lượng (**loss**), so sản phẩm với mẫu chuẩn (y).

```text
   x ──► [ z₁ = xW₁ + b₁ ] ──► [ h = ReLU(z₁) ] ──► [ z₂ = hW₂ + b₂ ] ──► [ p = σ(z₂) ] ──► Loss(p, y)
          Lớp ẩn: tuyến tính      phi tuyến          Lớp ra: tuyến tính     xác suất         so với nhãn
```

---

## 3. Tính tay từng bước

### 3.1. Bộ số của mạng

| Tham số | Giá trị | Shape |
|---|---|---|
| x | [1,0; 0,5] | (2,) |
| W₁ | [[0,5; −0,3], [0,2; 0,8]]: hàng 1 đi ra từ x₁, hàng 2 đi ra từ x₂ | (2, 2) |
| b₁ | [0,1; 0,1] | (2,) |
| W₂ | [0,6; −0,4] (từ h₁, h₂ vào out) | (2, 1) |
| b₂ | 0,05 | (1,) |
| y | 1 | |

Nhắc lại quy ước bài 3.2: W có shape **(lớp trước, lớp này)**. **Cột j** của W₁ chứa trọng số đi vào nơ-ron hⱼ.

### 3.2. Bước 1: lớp ẩn, phần tuyến tính

```text
  z₁[1] = x₁·W₁[1,1] + x₂·W₁[2,1] + b₁[1] = 1,0×0,5 + 0,5×0,2 + 0,1 = 0,5 + 0,1 + 0,1 = 0,7
  z₁[2] = x₁·W₁[1,2] + x₂·W₁[2,2] + b₁[2] = 1,0×(−0,3) + 0,5×0,8 + 0,1 = −0,3 + 0,4 + 0,1 = 0,2
```

### 3.3. Bước 2: lớp ẩn, kích hoạt ReLU

```text
  h₁ = ReLU(0,7) = max(0; 0,7) = 0,7
  h₂ = ReLU(0,2) = max(0; 0,2) = 0,2
```

Cả hai nơ-ron đều "bật" (z > 0), nên ReLU giữ nguyên giá trị.

### 3.4. Bước 3 và 4: lớp ra

```text
  z₂ = h₁·W₂[1] + h₂·W₂[2] + b₂ = 0,7×0,6 + 0,2×(−0,4) + 0,05 = 0,42 − 0,08 + 0,05 = 0,39

  p  = σ(0,39) = 1 / (1 + e^(−0,39)) = 1 / (1 + 0,6771) = 1 / 1,6771 ≈ 0,5963
```

**Mạng nói: xác suất vỡ nợ ≈ 59,6%.** Đáp án mini-game là **(C)**.

### 3.5. Bước 5: loss

Dùng **Log Loss** (Binary Cross-Entropy) từ bài 2.4. Vì y = 1, chỉ còn một vế:

```text
  L = −log(p) = −log(0,5963) ≈ 0,5170
```

**Bảng tổng kết. Hãy chép lại bảng này, bài 3.4 sẽ dùng:**

| Đại lượng | Giá trị |
|---|---|
| z₁ | [0,7; 0,2] |
| h | [0,7; 0,2] |
| z₂ | 0,39 |
| p | 0,5963 |
| L | 0,5170 |

**Đọc kết quả:** khách thật sự vỡ nợ, mà mạng chỉ cho 59,6%. Nếu mạng đoán 95% thì loss chỉ là −log(0,95) ≈ 0,05. Mạng "biết" là có rủi ro nhưng **chưa đủ tự tin**. Bài 3.4 sẽ tính xem cần chỉnh **từng trọng số** theo hướng nào để p tăng lên.

> **Trước bài 3.4, nghĩ thử:** muốn p tăng, z₂ phải tăng. Nhìn công thức z₂ = 0,6·h₁ − 0,4·h₂ + 0,05, bạn sẽ tăng hay giảm W₂[1]? Còn W₂[2]?

---

## 4. Dạng ma trận và code

### 4.1. Một mẫu

```python
import numpy as np

def relu(z):    return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-z))

x  = np.array([1.0, 0.5])
W1 = np.array([[0.5, -0.3],      # hàng 1: trọng số đi ra từ x1
               [0.2,  0.8]])     # hàng 2: trọng số đi ra từ x2
b1 = np.array([0.1, 0.1])
W2 = np.array([[0.6], [-0.4]])
b2 = np.array([0.05])
y  = 1

z1 = x @ W1 + b1          # bước 1: lớp ẩn, tuyến tính
h  = relu(z1)             # bước 2: kích hoạt
z2 = h @ W2 + b2          # bước 3: lớp ra, tuyến tính
p  = sigmoid(z2)          # bước 4: xác suất
L  = -np.log(p)           # bước 5: loss (vì y = 1)

print("z1 =", z1, "| h =", h)
print("z2 =", z2.round(4), "| p =", p.round(4), "| L =", L.round(4))
```

**Kết quả mẫu:**

```text
z1 = [0.7 0.2] | h = [0.7 0.2]
z2 = [0.39] | p = [0.5963] | L = [0.517]
```

Khớp với bảng tính tay. ✓

### 4.2. Cả một batch

Thực tế ta không tính từng khách. Ta xếp nhiều khách thành **ma trận X**, mỗi hàng một khách (vector hóa, bài 1.3). Thêm khách thứ hai: x = [−0,5; 1,5], **không vỡ nợ** (y = 0).

```python
X = np.array([[ 1.0, 0.5],      # khách 1: vỡ nợ
              [-0.5, 1.5]])     # khách 2: trả tốt
Y = np.array([1, 0])

Z1 = X @ W1 + b1                # (2, 2) @ (2, 2) + (2,) → (2, 2): b1 được cộng vào MỌI hàng (broadcasting)
H  = relu(Z1)
Z2 = H @ W2 + b2                # (2, 2) @ (2, 1) → (2, 1)
P  = sigmoid(Z2).ravel()        # ravel: (2, 1) → (2,)
L  = -(Y * np.log(P) + (1 - Y) * np.log(1 - P))   # log loss từng khách (bài 2.4)

print(Z1); print(P.round(4)); print(L.round(4), "| loss trung bình:", L.mean().round(4))
```

**Kết quả mẫu:**

```text
[[0.7  0.2 ]
 [0.15 1.45]]
[0.5963 0.3917]
[0.517  0.4972] | loss trung bình: 0.5071
```

**Đọc kết quả:**
- Hàng 1 của Z1 giống hệt kết quả 1 mẫu ở trên. Hàng 2 là của khách 2. **Một phép nhân ma trận tính cho mọi khách cùng lúc.**
- Khách 2: z₁ = [−0,5×0,5 + 1,5×0,2 + 0,1; −0,5×(−0,3) + 1,5×0,8 + 0,1] = [0,15; 1,45]. Tự kiểm tra lại bằng tay!
- Khách 2 trả tốt, mạng cho 39% vỡ nợ: đúng hướng nhưng cũng chưa tự tin.
- Khi huấn luyện, ta dùng **loss trung bình** của cả batch (0,5071) làm "điểm số" chung.

### 4.3. Theo dõi shape

| Bước | Phép tính | Shape (batch n mẫu) | Với n = 2 |
|---|---|---|---|
| Vào | X | (n, 2) | (2, 2) |
| Lớp ẩn | Z1 = X @ W1 + b1 | (n, 2) @ (2, 2) → (n, 2) | (2, 2) |
| | H = ReLU(Z1) | (n, 2) | (2, 2) |
| Lớp ra | Z2 = H @ W2 + b2 | (n, 2) @ (2, 1) → (n, 1) | (2, 1) |
| | P = σ(Z2) | (n, 1) | (2, 1) |
| Loss | trung bình | một số | |

**Quy tắc nhân ma trận (bài 1.8):** `(a, b) @ (b, c) → (a, c)`. Hai số **ở giữa** phải bằng nhau. Số mẫu n đi xuyên suốt từ đầu đến cuối, không bao giờ đổi.

Với mạng thật của Project 2 (784 – 128 – 10) và batch 32 ảnh:

```text
  X (32, 784) @ W1 (784, 128) → (32, 128) → ReLU → @ W2 (128, 10) → (32, 10) → softmax → 32 hàng × 10 xác suất
```

---

## 5. Bắt đầu thư viện `mini_nn`

Từ bài này đến bài 3.7, ta dần dần xây một thư viện mạng nơ-ron **tự viết bằng NumPy**. Mỗi bài thêm một mảnh. Đến bài 3.8, bạn sẽ viết lại nó bằng PyTorch và thấy rõ PyTorch làm hộ những gì.

```text
  mini_nn
  ├── khoi_tao()     ← bài 3.3
  ├── forward()      ← bài 3.3
  ├── backward()     ← bài 3.4
  ├── optimizer      ← bài 3.5  (SGD, Momentum, Adam)
  ├── mini-batch     ← bài 3.6
  └── regularization ← bài 3.7  (Dropout, Early Stopping)
```

### 5.1. Khởi tạo tham số cho mạng bất kỳ

```python
def khoi_tao(kich_thuoc, seed=42):
    """kich_thuoc: danh sách số nơ-ron mỗi lớp, ví dụ [2, 16, 16, 1]."""
    rng = np.random.default_rng(seed)               # cố định seed để kết quả lặp lại được
    params = {}
    for i in range(1, len(kich_thuoc)):
        params[f"W{i}"] = rng.normal(0, 0.5, size=(kich_thuoc[i-1], kich_thuoc[i]))  # số ngẫu nhiên nhỏ
        params[f"b{i}"] = np.zeros(kich_thuoc[i])                                  # bias bắt đầu từ 0
    return params

params = khoi_tao([2, 16, 16, 1])
for ten, gia_tri in params.items():
    print(ten, gia_tri.shape)
print("Tổng tham số:", sum(v.size for v in params.values()))
```

**Kết quả mẫu:**

```text
W1 (2, 16)
b1 (16,)
W2 (16, 16)
b2 (16,)
W3 (16, 1)
b3 (1,)
Tổng tham số: 337
```

Kiểm tra bằng tay: (2×16 + 16) + (16×16 + 16) + (16×1 + 1) = 48 + 272 + 17 = **337** ✓.

> Vì sao trọng số khởi tạo **ngẫu nhiên** mà không phải bằng 0? Nếu mọi trọng số bằng nhau, mọi nơ-ron trong một lớp sẽ tính ra **giống hệt nhau** và học **giống hệt nhau**, nhiều nơ-ron cũng như một. Cách chọn độ lớn ngẫu nhiên tốt nhất (Xavier, He) sẽ học ở bài 3.7.

### 5.2. Forward cho mạng bất kỳ, có cache

```python
def forward(X, params):
    so_lop = len(params) // 2                 # mỗi lớp có 1 W và 1 b
    cache = {"A0": X}                         # A0 = đầu vào
    A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = sigmoid(Z) if i == so_lop else relu(Z)   # lớp cuối: sigmoid; lớp ẩn: ReLU
        cache[f"Z{i}"] = Z                    # lưu lại cho backward (bài 3.4)
        cache[f"A{i}"] = A
    return A, cache

def log_loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)          # tránh log(0) = -vô cùng
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
```

**Vì sao cần cache?** Bài 3.4 sẽ cho thấy: muốn tính gradient của một lớp, ta cần **đầu vào** của lớp đó (A trước) và **z** của nó (để biết ReLU đang "bật" hay "tắt"). Lưu lại khi forward thì không phải tính lại.

### 5.3. Chạy thử trên dữ liệu hai mặt trăng

```python
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
P, cache = forward(X, params)

print(P.shape, P[:5].ravel().round(3))
print("Loss:", round(log_loss(P.ravel(), y), 4))
print("Accuracy:", ((P.ravel() >= 0.5) == y).mean())
for ten, gia_tri in cache.items():
    print(ten, gia_tri.shape)
```

**Kết quả mẫu:**

```text
(500, 1) [0.59  0.601 0.618 0.456 0.531]
Loss: 0.6095
Accuracy: 0.718
A0 (500, 2)
Z1 (500, 16)
A1 (500, 16)
Z2 (500, 16)
A2 (500, 16)
Z3 (500, 1)
A3 (500, 1)
```

**Đọc kết quả:**
- Mạng **chưa học gì**: trọng số hoàn toàn ngẫu nhiên. Các xác suất đều lởn vởn quanh 0,5.
- Loss 0,61 gần với **ln 2 ≈ 0,693**, mức loss của việc đoán 50% cho mọi mẫu. Accuracy 72% chỉ là **may mắn** của bộ số ngẫu nhiên này (thử đổi `seed` sẽ thấy thay đổi nhiều).
- Cache lưu đủ Z và A của từng lớp, shape đúng như bảng ở mục 4.3.

Mạng đã biết **đoán**. Bài 3.4 sẽ dạy nó **học từ lỗi sai**.

---

## 6. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Viết `W1 @ x` thay vì `x @ W1` | Kết quả lệch so với tính tay, hoặc lỗi shape khi có batch | Theo quy ước: mỗi hàng của X là một mẫu, luôn viết `X @ W` |
| Nhầm hàng và cột của W | z₁ tính ra [0,35; 0,7] thay vì [0,7; 0,2] | Cột j = trọng số đi **vào** nơ-ron j; hàng i = trọng số đi **ra** từ đầu vào i |
| Quên b hoặc cộng b sai shape | Lỗi `operands could not be broadcast` | b có shape (số nơ-ron lớp này,), NumPy tự cộng vào mọi hàng |
| Dùng ReLU ở lớp ra của bài toán phân loại | Đầu ra lớn hơn 1, không phải xác suất | Lớp ra: sigmoid/softmax (bài 3.2, mục 7) |
| `log(0)` khi tính loss | Loss ra `inf` hoặc `nan` | Dùng `np.clip(p, 1e-12, 1 - 1e-12)` |
| Nhầm shape (n, 1) với (n,) | So sánh `P == y` ra ma trận (n, n) thay vì vector | Dùng `P.ravel()` trước khi so với y |

---

## 7. Ứng dụng trong thực tế

- **Mọi lần bạn dùng AI** là một lần forward: mở khóa điện thoại bằng khuôn mặt, Google Dịch một câu, chatbot trả lời... đều là đưa dữ liệu qua mạng để lấy dự đoán. Người ta gọi giai đoạn này là **inference** (suy luận).
- **Tối ưu chi phí:** forward chủ yếu là nhân ma trận, nên GPU (bài 3.8) và các kỹ thuật như quantization (bài C.6) giúp chạy nhanh và rẻ hơn.
- **Ước lượng tài nguyên:** đếm tham số và shape giúp kỹ sư biết mô hình cần bao nhiêu bộ nhớ trước khi chạy. Ví dụ 109.386 tham số × 4 byte (float32) ≈ 0,44 MB.

---

## 8. Tóm tắt

1. Forward = đưa dữ liệu qua từng lớp: `Z = A @ W + b`, `A = f(Z)`.
2. Mạng 2–2–1 của bài này cho p = 0,5963, L = 0,5170 (ghi nhớ cho bài 3.4).
3. Vector hóa: mỗi hàng của X là một mẫu, một phép nhân ma trận tính cả batch.
4. Quy tắc shape: `(n, vào) @ (vào, ra) → (n, ra)`. Số mẫu n không bao giờ đổi.
5. Loss của batch = trung bình loss các mẫu.
6. Cache lưu Z và A của từng lớp để dùng cho backward.
7. Trọng số khởi tạo ngẫu nhiên nhỏ, không khởi tạo bằng nhau.

```text
                    Forward propagation
                            │
      ┌─────────────────────┼─────────────────────┐
   Từng bước             Ma trận                mini_nn
   z = xW + b            X: (n, vào)            khoi_tao(): W ngẫu nhiên, b = 0
   h = ReLU(z)           (n,vào)@(vào,ra)       forward(): trả về A và cache
   p = σ(z₂)             → (n, ra)              log_loss(): có clip
   L = −log(p)           b cộng vào mọi hàng
```

---

## 9. Bài tập

1. **Tính tay** forward cho mạng ở mục 3, với khách hàng mới x = [0; 1] và y = 0. Tính z₁, h, z₂, p và L.
2. Giữ nguyên mạng ở mục 3, khách x = [−1; −0,5]. Tính z₁ và h. Có nơ-ron nào "tắt" không? Điều đó có nghĩa gì với dự đoán?
3. Viết shape của Z1, H, Z2, P khi đưa một batch **64 ảnh** vào mạng 784 – 256 – 128 – 10.
4. Dùng `khoi_tao` và `forward` ở mục 5, thử 5 giá trị `seed` khác nhau trên dữ liệu hai mặt trăng. In loss và accuracy cho mỗi seed. Nhận xét.
5. **Thử thách:** sửa hàm `forward` để lớp ra dùng **softmax** khi số nơ-ron lớp ra lớn hơn 1. Thử với mạng [4, 8, 3] và 5 mẫu ngẫu nhiên; kiểm tra mỗi hàng đầu ra cộng lại bằng 1.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. z₁ = [0×0,5 + 1×0,2 + 0,1; 0×(−0,3) + 1×0,8 + 0,1] = **[0,3; 0,9]**. h = **[0,3; 0,9]**. z₂ = 0,3×0,6 + 0,9×(−0,4) + 0,05 = 0,18 − 0,36 + 0,05 = **−0,13**. p = σ(−0,13) ≈ **0,4675**. y = 0 nên L = −log(1 − 0,4675) = −log(0,5325) ≈ **0,630**.
2. z₁ = [−1×0,5 + (−0,5)×0,2 + 0,1; −1×(−0,3) + (−0,5)×0,8 + 0,1] = [−0,5; 0]. h = **[0; 0]**. Cả hai nơ-ron đều không truyền gì đi tiếp (h₂: z = 0 cho ReLU = 0). Khi đó z₂ = b₂ = 0,05 và p = σ(0,05) ≈ 0,512, **bất kể** đặc trưng của khách là gì trong vùng này. Mạng "mù" với những khách như vậy. Bài 3.4 sẽ cho thấy: nơ-ron tắt thì gradient qua nó cũng bằng 0.
3. Z1: (64, 256); H1: (64, 256); Z2: (64, 128); H2: (64, 128); Z3: (64, 10); P: (64, 10).
4. Code:
```python
for s in [0, 1, 2, 3, 42]:
    P, _ = forward(X, khoi_tao([2, 16, 16, 1], seed=s))
    print(s, round(log_loss(P.ravel(), y), 3), ((P.ravel() >= 0.5) == y).mean())
```
   Kết quả mẫu (seed: loss, accuracy): 0: 0,661 / 0,536; 1: 0,770 / 0,236; 2: 0,834 / 0,502; 3: 1,251 / 0,5; 42: 0,609 / 0,718. Loss và accuracy **thay đổi rất nhiều** theo seed: accuracy từ 24% đến 72%, có seed còn tệ hơn đoán bừa. Mạng chưa học thì kết quả chỉ là may rủi.
5. Code:
```python
def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

def forward(X, params):
    so_lop = len(params) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        if i < so_lop:
            A = relu(Z)
        elif Z.shape[1] == 1:
            A = sigmoid(Z)          # nhị phân
        else:
            A = softmax(Z)          # nhiều lớp
        cache[f"Z{i}"], cache[f"A{i}"] = Z, A
    return A, cache

P, _ = forward(np.random.default_rng(0).normal(size=(5, 4)), khoi_tao([4, 8, 3]))
print(P.round(3), P.sum(axis=1))    # mỗi hàng cộng lại bằng 1
```

---

## 10. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Forward propagation là gì? | Đưa dữ liệu qua từng lớp từ vào đến ra để có dự đoán (và loss). |
| Hai phép tính ở mỗi lớp? | Z = A @ W + b (tuyến tính), rồi A = f(Z) (kích hoạt). |
| Mạng 2–2–1 của bài cho p và L bằng bao nhiêu? | p ≈ 0,5963; L ≈ 0,5170. |
| (32, 784) @ (784, 128) ra shape gì? | (32, 128). |
| Bias b có shape gì, cộng vào thế nào? | (số nơ-ron lớp này,); NumPy tự cộng vào mọi hàng (broadcasting). |
| Logit là gì? | Giá trị z của lớp ra, trước sigmoid/softmax. |
| Cache dùng để làm gì? | Lưu Z và A của từng lớp khi forward để dùng cho backward. |
| Vì sao không khởi tạo mọi trọng số bằng 0? | Mọi nơ-ron trong lớp sẽ giống hệt nhau và học giống hệt nhau. |
| Loss của mạng đoán 50% cho mọi mẫu nhị phân? | ln 2 ≈ 0,693. |
| Vì sao clip p trước khi lấy log? | Tránh log(0) = −∞ làm loss thành inf/nan. |

**Bài tiếp theo:** 3.4 – Backpropagation bằng ví dụ số: mạng học từ lỗi sai như thế nào.
