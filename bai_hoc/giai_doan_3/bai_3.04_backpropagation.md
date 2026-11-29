# Bài 3.4 – Backpropagation bằng ví dụ số

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *So sánh ví von*

## 🎯 Sau bài này bạn sẽ

- Hiểu **backpropagation** là gì: dùng **quy tắc chuỗi** để tính gradient của loss theo **mọi** trọng số, đi ngược từ lớp ra về lớp vào.
- Tính tay toàn bộ gradient cho mạng 2–2–1 của bài 3.3, cập nhật một bước và thấy loss giảm.
- Nắm **4 công thức** backprop dạng ma trận, dùng được cho mạng bao nhiêu lớp cũng được.
- Viết hàm `backward()` cho `mini_nn`, kiểm tra bằng **gradient checking**, và huấn luyện mạng giải XOR, hai mặt trăng.
- Hiểu bằng con số vì sao mạng sâu dùng sigmoid bị **vanishing gradient** (gradient biến mất).

**Chia buổi:**
- **Buổi 1:** Mục 1 → 4 (ví von, ôn quy tắc chuỗi, tính tay backward trên mạng 2–2–1).
- **Buổi 2:** Mục 5 → 11 (dạng ma trận, gradient checking, huấn luyện, vanishing gradient, bài tập).

---

## 1. So sánh ví von: Dây chuyền làm bánh

Một xưởng bánh có dây chuyền 3 khâu: **trộn bột → nướng → phủ kem**. Hôm nay mẻ bánh ra **quá ngọt**. Quản lý cần biết phải chỉnh khâu nào, chỉnh bao nhiêu.

```text
  Bột, đường ──► [Trộn bột] ──► [Nướng] ──► [Phủ kem] ──► Bánh ──► Khách chê: "quá ngọt!"
                     ▲              ▲             ▲                       │
                     └──────────────┴─────────────┴───────────────────────┘
                              Truy ngược trách nhiệm: đi từ CUỐI về ĐẦU
```

Quản lý đi **ngược** dây chuyền:
1. **Khâu phủ kem** (gần khách nhất): "Kem đóng góp bao nhiêu vào độ ngọt?" Dễ đo, vì nó ảnh hưởng trực tiếp.
2. **Khâu nướng:** không tự thêm đường, nhưng nướng lâu làm caramel hóa → ngọt hơn. Mức ảnh hưởng của khâu nướng = (nướng ảnh hưởng tới bánh bao nhiêu) × (bánh ảnh hưởng tới độ ngọt bao nhiêu).
3. **Khâu trộn bột** (xa nhất): trách nhiệm của nó phải **nhân qua** cả hai khâu sau.

Đó chính là **backpropagation**: lỗi ở cuối được **chia trách nhiệm ngược** về từng trọng số. Trách nhiệm của một khâu xa = **tích** các mức ảnh hưởng dọc đường đi. Phép "nhân dọc đường đi" đó là **quy tắc chuỗi** (bài 1.9).

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Backpropagation (backward pass) | Lan truyền ngược | Tính gradient của loss theo mọi tham số, đi từ lớp ra về lớp vào | Tính ∂L/∂W₁ cho mạng 2–2–1 |
| Gradient | Gradient | Vector đạo hàm riêng, chỉ hướng làm loss tăng nhanh nhất (bài 1.9) | ∂L/∂W₂ = [−0,28; −0,08] |
| Chain rule | Quy tắc chuỗi | Đạo hàm của hàm lồng nhau = tích đạo hàm từng tầng | ∂L/∂z = ∂L/∂p × ∂p/∂z |
| Computational graph | Đồ thị tính toán | Sơ đồ các phép tính nối nhau, dùng để lần ngược đạo hàm | x → z → p → L |
| Gradient checking | Kiểm tra gradient | So gradient tính bằng công thức với gradient tính bằng số | Sai lệch < 1e-7 là đúng |
| Vanishing gradient | Gradient biến mất | Gradient nhỏ dần khi đi ngược qua nhiều lớp, lớp đầu gần như không học | Sigmoid 10 lớp: gradient lớp 1 ≈ 1e-8 |

---

## 2. Ôn quy tắc chuỗi bằng đồ thị tính toán

### 2.1. Ví dụ nhỏ

Một nơ-ron, một trọng số: z = w·x, p = σ(z), L = −log(p). Với x = 2, w = 0,5, y = 1.

```text
  Forward (đi xuôi, tính giá trị):

    w = 0,5 ─┐
             ├─► [ × ] ─► z = 1 ─► [ σ ] ─► p = 0,731 ─► [ −log ] ─► L = 0,313
    x = 2 ───┘

  Backward (đi ngược, tính đạo hàm):

    ∂L/∂w = ? ◄─ [ × ] ◄─ ∂L/∂z = ? ◄─ [ σ ] ◄─ ∂L/∂p = ? ◄─ [ −log ] ◄─ ∂L/∂L = 1
```

**Đi ngược từng nút**, mỗi nút chỉ cần biết đạo hàm **cục bộ** của nó:

| Nút | Đạo hàm cục bộ | Giá trị | Nhân dồn từ phải sang |
|---|---|---|---|
| L = −log(p) | ∂L/∂p = −1/p | −1/0,731 = −1,368 | ∂L/∂p = **−1,368** |
| p = σ(z) | ∂p/∂z = p(1 − p) | 0,731 × 0,269 = 0,197 | ∂L/∂z = −1,368 × 0,197 = **−0,269** |
| z = w·x | ∂z/∂w = x | 2 | ∂L/∂w = −0,269 × 2 = **−0,538** |

**Đọc kết quả:** ∂L/∂w = −0,538 < 0 → **tăng w** thì loss giảm. Hợp lý: tăng w → z tăng → p tăng gần 1 → dự đoán đúng hơn (y = 1).

### 2.2. Một "phép màu" nhỏ: sigmoid + log loss

Để ý dòng thứ hai: ∂L/∂z = −0,269. Và 1 − p = 1 − 0,731 = 0,269. Không phải trùng hợp:

```text
  ∂L/∂z = ∂L/∂p × ∂p/∂z = (−1/p) × p(1 − p) = −(1 − p) = p − 1 = p − y   (với y = 1)
```

Làm tương tự với y = 0 cũng ra **p − y**. Vậy với lớp ra **sigmoid + log loss**:

```text
  ∂L/∂z_ra = p − y        ("dự đoán trừ thật", đơn giản đến bất ngờ)
```

Kết quả tương tự với **softmax + cross-entropy** cho bài toán nhiều lớp (bài 3.5). Đây là một lý do lớn để luôn ghép sigmoid/softmax với log loss.

---

## 3. Tính tay backward cho mạng 2–2–1

### 3.1. Nhắc lại forward (bài 3.3)

```text
       x₁ = 1,0 ─┬─(0,5)──► z₁[1] = 0,7 ─► h₁ = 0,7 ─(0,6)──┐
                 └─(−0,3)─┐                                  ▼
                          ╳                                z₂ = 0,39 ─► p = 0,5963 ─► L = 0,5170
                 ┌─(0,2)──┘                                  ▲          (y = 1)
       x₂ = 0,5 ─┴─(0,8)──► z₁[2] = 0,2 ─► h₂ = 0,2 ─(−0,4)─┘

       b₁ = [0,1; 0,1]                               b₂ = 0,05
```

### 3.2. Bước 1: lớp ra

```text
  ∂L/∂z₂ = p − y = 0,5963 − 1 = −0,4037
```

Ký hiệu gọn: viết **dz₂** thay cho ∂L/∂z₂, **dW₂** thay cho ∂L/∂W₂, v.v.

### 3.3. Bước 2: gradient của W₂ và b₂

z₂ = h₁·W₂[1] + h₂·W₂[2] + b₂. Đạo hàm của z₂ theo W₂[1] là h₁, theo W₂[2] là h₂, theo b₂ là 1:

```text
  dW₂[1] = dz₂ × h₁ = −0,4037 × 0,7 = −0,2826
  dW₂[2] = dz₂ × h₂ = −0,4037 × 0,2 = −0,0807
  db₂    = dz₂ × 1  = −0,4037
```

**Trả lời câu hỏi cuối bài 3.3:** cả dW₂[1] và dW₂[2] đều **âm** → Gradient Descent sẽ **tăng** cả hai. W₂[1] = 0,6 tăng lên (h₁ đóng góp nhiều hơn). W₂[2] = −0,4 tăng lên (bớt âm, tức h₂ bớt "kéo xuống").

> **Quy luật 1:** gradient của một trọng số = (gradient ở **đầu ra** của nó) × (giá trị **đầu vào** của nó). Đầu vào lớn → trọng số chịu trách nhiệm nhiều. Vì h₁ = 0,7 lớn hơn h₂ = 0,2, nên |dW₂[1]| lớn hơn |dW₂[2]| (0,2826 so với 0,0807).

### 3.4. Bước 3: truyền ngược về lớp ẩn

z₂ phụ thuộc h₁ qua trọng số W₂[1], phụ thuộc h₂ qua W₂[2]:

```text
  dh₁ = dz₂ × W₂[1] = −0,4037 × 0,6    = −0,2422
  dh₂ = dz₂ × W₂[2] = −0,4037 × (−0,4) = +0,1615
```

> **Quy luật 2:** gradient truyền ngược về lớp trước = (gradient ở đầu ra) × (**trọng số** nối hai lớp). Đây là phép "chia trách nhiệm".

**Đọc bằng lời:** dh₁ âm → muốn loss giảm thì h₁ nên **tăng**. dh₂ dương → h₂ nên **giảm** (vì h₂ đang bị nhân với trọng số âm, kéo z₂ xuống).

### 3.5. Bước 4: qua hàm ReLU

h = ReLU(z₁). Đạo hàm ReLU: 1 nếu z > 0, ngược lại 0. Cả z₁[1] = 0,7 và z₁[2] = 0,2 đều dương:

```text
  dz₁[1] = dh₁ × ReLU'(0,7) = −0,2422 × 1 = −0,2422
  dz₁[2] = dh₂ × ReLU'(0,2) = +0,1615 × 1 = +0,1615
```

> **Quy luật 3:** đi qua hàm kích hoạt = **nhân** với đạo hàm của nó. Với ReLU: nơ-ron đang bật thì gradient đi qua nguyên vẹn; nơ-ron đang tắt (z ≤ 0) thì gradient **bị chặn hoàn toàn** (nhân 0).

### 3.6. Bước 5: gradient của W₁ và b₁

Áp dụng lại Quy luật 1. Trọng số W₁[i, j] nối đầu vào xᵢ tới nơ-ron j:

```text
  dW₁[i, j] = dz₁[j] × xᵢ
```

| | → h₁ (dz₁[1] = −0,2422) | → h₂ (dz₁[2] = +0,1615) |
|---|---|---|
| từ x₁ = 1,0 | 1,0 × (−0,2422) = **−0,2422** | 1,0 × 0,1615 = **0,1615** |
| từ x₂ = 0,5 | 0,5 × (−0,2422) = **−0,1211** | 0,5 × 0,1615 = **0,0807** |

```text
  db₁ = dz₁ = [−0,2422; 0,1615]
```

### 3.7. Bảng tổng kết gradient

| Tham số | Giá trị hiện tại | Gradient |
|---|---|---|
| W₁ | [[0,5; −0,3], [0,2; 0,8]] | [[−0,2422; 0,1615], [−0,1211; 0,0807]] |
| b₁ | [0,1; 0,1] | [−0,2422; 0,1615] |
| W₂ | [0,6; −0,4] | [−0,2826; −0,0807] |
| b₂ | 0,05 | −0,4037 |

### 3.8. Bước 6: cập nhật và kiểm tra

Gradient Descent (bài 1.9) với learning rate η = 0,5: **tham số mới = tham số cũ − η × gradient**.

```text
  W₂ mới = [0,6 − 0,5×(−0,2826); −0,4 − 0,5×(−0,0807)] = [0,7413; −0,3596]
  b₂ mới = 0,05 − 0,5×(−0,4037) = 0,2519
  W₁ mới = [[0,6211; −0,3807], [0,2606; 0,7596]]
  b₁ mới = [0,2211; 0,0193]
```

Forward lại với trọng số mới:

```text
  z₁ = [0,9725; 0,0183]  →  h = [0,9725; 0,0183]
  z₂ = 0,9725×0,7413 + 0,0183×(−0,3596) + 0,2519 = 0,9662
  p  = σ(0,9662) = 0,7244
  L  = −log(0,7244) = 0,3225
```

| | Trước | Sau 1 bước |
|---|---|---|
| p (xác suất vỡ nợ, thật là 1) | 0,5963 | **0,7244** |
| Loss | 0,5170 | **0,3225** |

**Mạng đã học!** Chỉ sau một bước, nó tự tin hơn vào câu trả lời đúng. Để ý cách nó học: h₁ (nơ-ron "có ích", nối với trọng số dương) được đẩy mạnh lên (0,7 → 0,97), còn h₂ (nơ-ron "kéo xuống") gần như bị tắt (0,2 → 0,02).

---

## 4. Toàn cảnh: forward và backward

```text
  FORWARD  ───────────────────────────────────────────────────────────────►
     x ──► z₁ = xW₁ + b₁ ──► h = ReLU(z₁) ──► z₂ = hW₂ + b₂ ──► p = σ(z₂) ──► L

  BACKWARD ◄───────────────────────────────────────────────────────────────
   dW₁ = xᵀ·dz₁      dz₁ = dh ⊙ ReLU'(z₁)    dh = dz₂·W₂ᵀ      dz₂ = p − y
   db₁ = dz₁                                 dW₂ = hᵀ·dz₂
                                             db₂ = dz₂
```

(⊙ là nhân từng phần tử, tức `*` trong NumPy; ᵀ là chuyển vị, tức `.T`.)

**Vì sao backprop nhanh?** Mỗi gradient được tính **một lần** rồi dùng lại cho lớp trước (dz₂ dùng cho cả dW₂ lẫn dh). Chi phí một lần backward chỉ khoảng gấp đôi một lần forward, dù mạng có hàng tỷ tham số. Nếu tính đạo hàm riêng cho từng tham số bằng cách "nhích thử" thì phải forward lại hàng tỷ lần.

---

## 5. Dạng ma trận cho cả batch

### 5.1. Bốn công thức

Với lớp thứ l, đầu vào A_{l−1} (shape (n, vào)), Z_l = A_{l−1} @ W_l + b_l:

| # | Công thức | Code NumPy | Shape |
|---|---|---|---|
| 1 | Lớp ra: dZ = (P − Y) / n | `dZ = (P - Y) / n` | (n, ra) |
| 2 | dW_l = A_{l−1}ᵀ @ dZ_l | `A_truoc.T @ dZ` | (vào, n) @ (n, ra) → (vào, ra) ✓ giống W |
| 3 | db_l = tổng dZ_l theo các mẫu | `dZ.sum(axis=0)` | (ra,) ✓ giống b |
| 4 | dZ_{l−1} = (dZ_l @ W_lᵀ) ⊙ f'(Z_{l−1}) | `(dZ @ W.T) * (Z_truoc > 0)` | (n, ra) @ (ra, vào) → (n, vào) |

- **Chia n** ở công thức 1 vì loss là **trung bình** của n mẫu (bài 3.3, mục 4.2).
- **Mẹo kiểm tra:** gradient của tham số nào **luôn có cùng shape** với tham số đó. Sai shape là sai công thức.
- Công thức 2 tự **cộng dồn** đóng góp của n mẫu nhờ phép nhân ma trận. Công thức 3 cộng dồn bằng `.sum`.

### 5.2. Thêm `backward()` vào `mini_nn`

```python
import numpy as np

# --- Các hàm từ bài 3.3 ---
def sigmoid(z): return 1 / (1 + np.exp(-z))
def relu(z):    return np.maximum(0, z)

def khoi_tao(kich_thuoc, seed=42):
    rng = np.random.default_rng(seed)
    params = {}
    for i in range(1, len(kich_thuoc)):
        params[f"W{i}"] = rng.normal(0, 0.5, size=(kich_thuoc[i-1], kich_thuoc[i]))
        params[f"b{i}"] = np.zeros(kich_thuoc[i])
    return params

def forward(X, params):
    so_lop = len(params) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = sigmoid(Z) if i == so_lop else relu(Z)
        cache[f"Z{i}"], cache[f"A{i}"] = Z, A
    return A, cache

def log_loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# --- MỚI: backward ---
def backward(y, params, cache):
    so_lop = len(params) // 2
    n = len(y)
    grads = {}
    dZ = (cache[f"A{so_lop}"] - y.reshape(-1, 1)) / n          # công thức 1: lớp ra
    for i in range(so_lop, 0, -1):                             # đi ngược từ lớp cuối về lớp 1
        grads[f"W{i}"] = cache[f"A{i-1}"].T @ dZ               # công thức 2
        grads[f"b{i}"] = dZ.sum(axis=0)                        # công thức 3
        if i > 1:
            dA = dZ @ params[f"W{i}"].T                        # truyền ngược về lớp trước
            dZ = dA * (cache[f"Z{i-1}"] > 0)                   # công thức 4: qua ReLU
    return grads
```

### 5.3. Kiểm tra với bảng tính tay

```python
np.set_printoptions(precision=4, suppress=True)
params = {"W1": np.array([[0.5, -0.3], [0.2, 0.8]]), "b1": np.array([0.1, 0.1]),
          "W2": np.array([[0.6], [-0.4]]),             "b2": np.array([0.05])}
X = np.array([[1.0, 0.5]]); y = np.array([1])

P, cache = forward(X, params)
grads = backward(y, params, cache)
for ten, g in grads.items():
    print(ten, g.ravel())
```

**Kết quả mẫu:**

```text
W2 [-0.2826 -0.0807]
b2 [-0.4037]
W1 [-0.2422  0.1615 -0.1211  0.0807]
b1 [-0.2422  0.1615]
```

Khớp hoàn toàn với bảng ở mục 3.7 (W1 được in dàn thành một hàng: [W₁[1,1], W₁[1,2], W₁[2,1], W₁[2,2]]). ✓

---

## 6. Gradient checking: tự kiểm tra code backward

### 6.1. Ý tưởng

Tự viết backward rất dễ sai (nhầm chuyển vị, quên chia n...) mà code **vẫn chạy**, chỉ là học kém. Cách bắt lỗi: tính gradient bằng **cách "dò bằng chân"** của bài 1.9 rồi so sánh.

```text
              L(w + ε) − L(w − ε)
  ∂L/∂w ≈  ───────────────────────        với ε rất nhỏ, ví dụ 0,00001
                     2ε
```

| Ký hiệu | Ý nghĩa |
|---|---|
| ε (ép-xi-lon) | Một lượng nhích rất nhỏ |
| L(w + ε) | Loss khi nhích w lên một chút (các tham số khác giữ nguyên) |
| L(w − ε) | Loss khi nhích w xuống một chút |

**Thước đo sai lệch tương đối:**

```text
  sai_lech = ‖g_số − g_công_thức‖ / (‖g_số‖ + ‖g_công_thức‖)
```

(‖·‖ là độ dài vector, `np.linalg.norm`.) Quy tắc ngón tay cái: **< 1e-7: đúng**; 1e-7 đến 1e-4: đáng nghi; **> 1e-4: gần như chắc chắn có lỗi**.

### 6.2. Code

```python
def grad_check(X, y, params, eps=1e-5):
    P, cache = forward(X, params)
    grads = backward(y, params, cache)
    for ten in params:
        g_so = np.zeros_like(params[ten])
        for idx in np.ndindex(params[ten].shape):        # duyệt từng phần tử của tham số
            goc = params[ten][idx]
            params[ten][idx] = goc + eps
            L_cong = log_loss(forward(X, params)[0].ravel(), y)
            params[ten][idx] = goc - eps
            L_tru = log_loss(forward(X, params)[0].ravel(), y)
            params[ten][idx] = goc                       # trả lại giá trị cũ
            g_so[idx] = (L_cong - L_tru) / (2 * eps)
        sai_lech = np.linalg.norm(g_so - grads[ten]) / (np.linalg.norm(g_so) + np.linalg.norm(grads[ten]))
        print(f"{ten}: sai lệch = {sai_lech:.1e}")

from sklearn.datasets import make_moons
X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
grad_check(X[:20], y[:20], khoi_tao([2, 16, 16, 1]))     # 20 mẫu là đủ để kiểm tra
```

**Kết quả mẫu:**

```text
W1: sai lệch = 2.8e-11
b1: sai lệch = 5.0e-11
W2: sai lệch = 8.8e-11
b2: sai lệch = 1.5e-10
W3: sai lệch = 2.0e-11
b3: sai lệch = 1.8e-11
```

Mọi sai lệch đều nhỏ hơn 1e-7 rất xa → **backward đúng**. ✓

> Gradient checking **rất chậm** (mỗi tham số phải forward 2 lần), chỉ dùng để **kiểm tra code** trên vài mẫu và mạng nhỏ, không bao giờ dùng để huấn luyện. Từ bài 3.8, PyTorch tự tính gradient cho bạn, nhưng hiểu cách kiểm tra này vẫn giúp bạn khi tự viết một lớp đặc biệt.

---

## 7. Huấn luyện: mạng tự học

### 7.1. XOR, lần này không chọn tay

Ở bài 3.2 ta phải **chọn tay** trọng số giải XOR. Giờ để mạng **tự học**:

```python
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])

params = khoi_tao([2, 4, 1], seed=42)          # 2 đầu vào, 4 nơ-ron ẩn, 1 đầu ra
for epoch in range(5001):
    P, cache = forward(X_xor, params)                         # 1. forward
    if epoch in [0, 100, 500, 1000, 2000, 5000]:
        print(epoch, round(log_loss(P.ravel(), y_xor), 4), P.ravel().round(3))
    grads = backward(y_xor, params, cache)                    # 2. backward
    for ten in params:
        params[ten] -= 0.5 * grads[ten]                       # 3. cập nhật, lr = 0,5
```

**Kết quả mẫu:**

```text
0 0.6925 [0.5   0.507 0.586 0.578]
100 0.2782 [0.277 0.655 0.961 0.277]
500 0.0086 [0.014 0.997 0.997 0.014]
1000 0.0036 [0.006 0.999 0.999 0.006]
2000 0.0016 [0.003 1.    1.    0.003]
5000 0.0006 [0.001 1.    1.    0.001]
```

Bắt đầu từ trọng số ngẫu nhiên (đoán ~50% cho mọi mẫu), sau 500 epoch mạng đã đoán đúng XOR với độ tự tin trên 98%. Bài toán làm Perceptron "bó tay" năm 1969 giờ được giải trong vài giây. 🎉

### 7.2. Hai mặt trăng

```python
from sklearn.model_selection import train_test_split

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
params = khoi_tao([2, 16, 16, 1])
lich_su_loss = []

for epoch in range(3001):
    P, cache = forward(Xtr, params)
    lich_su_loss.append(log_loss(P.ravel(), ytr))
    if epoch in [0, 100, 500, 1000, 2000, 3000]:
        acc_test = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
        print(f"epoch {epoch:>4} | loss train {lich_su_loss[-1]:.4f} | acc test {acc_test:.2f}")
    grads = backward(ytr, params, cache)
    for ten in params:
        params[ten] -= 0.5 * grads[ten]
```

**Kết quả mẫu:**

```text
epoch    0 | loss train 0.6165 | acc test 0.76
epoch  100 | loss train 0.1811 | acc test 0.96
epoch  500 | loss train 0.0526 | acc test 0.99
epoch 1000 | loss train 0.0422 | acc test 0.99
epoch 2000 | loss train 0.0315 | acc test 0.99
epoch 3000 | loss train 0.0262 | acc test 0.98
```

**Đọc kết quả:**
- Mạng tự viết **100% bằng NumPy** đạt 99% trên test, ngang `MLPClassifier` ở bài 3.2.
- Loss train **vẫn tiếp tục giảm** đến epoch 3000, nhưng accuracy test **giảm nhẹ** từ 0,99 xuống 0,98. Dấu hiệu sớm của **overfitting** (bài 2.6): mạng bắt đầu "học thuộc" nhiễu của train. Bài 3.7 sẽ dạy cách dừng đúng lúc (Early Stopping).
- Vẽ `lich_su_loss` bằng `plt.plot` (như bài 1.9): đường loss rơi nhanh trong 100 epoch đầu rồi thoải dần.

---

## 8. Vanishing gradient: vì sao mạng sâu cần ReLU

### 8.1. Bằng phép tính

Bài 3.2: đạo hàm sigmoid **tối đa 0,25**. Theo Quy luật 3, mỗi lần gradient đi ngược qua một lớp sigmoid, nó bị **nhân với một số ≤ 0,25**. Qua 10 lớp:

```text
  0,25¹⁰ ≈ 0,00000095 ≈ 1e-6     (đây là trường hợp TỐT NHẤT)
```

Gradient đến lớp đầu tiên bé đến mức lớp đó **gần như không học**. Với ReLU, đạo hàm ở phía dương bằng **1**, nhân bao nhiêu lần vẫn là 1.

### 8.2. Bằng thí nghiệm

Tạo mạng sâu 10 lớp ẩn, mỗi lớp 32 nơ-ron. Đo **độ lớn trung bình của gradient** ở từng lớp, so sánh sigmoid và ReLU cho lớp ẩn. (Độ lớn trọng số ban đầu được chọn theo cách chuẩn cho từng hàm kích hoạt, sẽ giải thích ở bài 3.7.)

```python
def forward_kh(X, params, kich_hoat):
    so_lop = len(params) // 2
    cache = {"A0": X}; A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = sigmoid(Z) if (i == so_lop or kich_hoat == "sigmoid") else relu(Z)
        cache[f"Z{i}"], cache[f"A{i}"] = Z, A
    return A, cache

def backward_kh(y, params, cache, kich_hoat):
    so_lop = len(params) // 2; n = len(y); grads = {}
    dZ = (cache[f"A{so_lop}"] - y.reshape(-1, 1)) / n
    for i in range(so_lop, 0, -1):
        grads[f"W{i}"] = cache[f"A{i-1}"].T @ dZ
        grads[f"b{i}"] = dZ.sum(axis=0)
        if i > 1:
            dA = dZ @ params[f"W{i}"].T
            if kich_hoat == "sigmoid":
                A = cache[f"A{i-1}"]
                dZ = dA * A * (1 - A)                    # đạo hàm sigmoid = a(1 − a)
            else:
                dZ = dA * (cache[f"Z{i-1}"] > 0)         # đạo hàm ReLU
    return grads

def khoi_tao_chuan(kich_thuoc, he_so, seed=0):
    rng = np.random.default_rng(seed); params = {}
    for i in range(1, len(kich_thuoc)):
        do_lech = np.sqrt(he_so / kich_thuoc[i-1])       # Xavier (he_so=1) hoặc He (he_so=2), bài 3.7
        params[f"W{i}"] = rng.normal(0, do_lech, (kich_thuoc[i-1], kich_thuoc[i]))
        params[f"b{i}"] = np.zeros(kich_thuoc[i])
    return params

kich_thuoc = [2] + [32] * 10 + [1]                       # 10 lớp ẩn
for kh, he_so in [("sigmoid", 1), ("relu", 2)]:
    params = khoi_tao_chuan(kich_thuoc, he_so)
    P, cache = forward_kh(Xtr, params, kh)
    grads = backward_kh(ytr, params, cache, kh)
    print(f"{kh:>7}:", [f"{np.abs(grads[f'W{i}']).mean():.0e}" for i in range(1, 12)])
```

**Kết quả mẫu** (lớp 1 bên trái, lớp ra bên phải):

```text
sigmoid: ['1e-08', '1e-08', '4e-08', '2e-07', '8e-07', '5e-06', '2e-05', '7e-05', '3e-04', '1e-03', '4e-02']
   relu: ['1e-02', '8e-03', '9e-03', '1e-02', '1e-02', '2e-02', '1e-02', '9e-03', '6e-03', '6e-03', '8e-02']
```

**Đọc kết quả:**
- **Sigmoid:** gradient ở lớp ra là 0,04, nhưng đến lớp 1 chỉ còn **0,00000001**: nhỏ đi khoảng **4 triệu lần**. Lớp 1 gần như đứng yên dù lớp cuối học rất nhanh.
- **ReLU:** gradient ở mọi lớp đều cùng cỡ 0,01. Lớp nào cũng học được.
- Đây là lý do lịch sử khiến mạng sâu khó huấn luyện cho đến khoảng những năm 2010, và là lý do **ReLU trở thành mặc định**. Các kỹ thuật khác giúp chống vanishing gradient: khởi tạo trọng số đúng cách và Batch Normalization (bài 3.7), kết nối tắt trong ResNet (bài CV2.3), cổng trong LSTM (bài 3.11).

> **Ngược lại: exploding gradient (gradient bùng nổ).** Nếu các số nhân dọc đường đi **lớn hơn 1** (ví dụ trọng số quá lớn), gradient lại phình to theo cấp số nhân, loss nhảy thành `nan`. Hay gặp ở RNN (bài 3.11).

---

## 9. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên chia n ở lớp ra | Gradient lớn gấp n lần, phải dùng lr rất nhỏ; đổi batch size là mọi thứ thay đổi | `dZ = (P - Y) / n` vì loss là trung bình |
| Nhầm `A.T @ dZ` thành `dZ @ A` hoặc quên `.T` | Lỗi shape, hoặc gradient sai shape | Gradient của tham số phải **cùng shape** với tham số |
| Quên nhân đạo hàm ReLU | Gradient check báo sai lệch lớn (> 1e-4) | `dZ = dA * (Z > 0)`, dùng Z của **lớp đó**, lấy từ cache |
| Cập nhật trọng số **trước khi** tính xong mọi gradient | Gradient của lớp trước dùng W đã bị đổi | Tính hết `grads` rồi mới cập nhật |
| y shape (n,) trừ P shape (n, 1) | `P - y` ra ma trận (n, n), loss vẫn chạy nhưng học sai | `y.reshape(-1, 1)` trước khi trừ |
| Nghĩ backprop là "thuật toán học" | Nhầm vai trò | Backprop chỉ **tính gradient**. Việc **cập nhật** là của optimizer (Gradient Descent, Adam... bài 3.5) |

---

## 10. Ứng dụng trong thực tế

- **Mọi mô hình Deep Learning** đều học bằng backprop: từ mô hình nhận diện biển số xe (CV) đến ChatGPT (NLP). Chỉ khác số lớp và loại lớp.
- **Autograd của PyTorch** (bài 3.8) tự động dựng đồ thị tính toán khi forward và tự làm đúng các bước bạn vừa tính tay khi gọi `loss.backward()`.
- **Giải thích mô hình:** gradient của đầu ra theo **đầu vào** (thay vì theo trọng số) cho biết pixel nào trong ảnh ảnh hưởng nhiều nhất đến quyết định. Người ta vẽ thành "bản đồ nổi bật" (saliency map) để kiểm tra mô hình y tế có nhìn đúng vùng tổn thương hay không.

---

## 11. Tóm tắt

1. Backprop = quy tắc chuỗi, áp dụng ngược từ loss về từng trọng số.
2. Sigmoid/softmax + log loss: gradient ở lớp ra chỉ là **p − y**.
3. Gradient trọng số = gradient đầu ra × giá trị đầu vào: `dW = Aᵀ @ dZ`.
4. Truyền ngược = nhân với trọng số rồi nhân với đạo hàm hàm kích hoạt: `dZ_trước = (dZ @ Wᵀ) ⊙ f'(Z_trước)`.
5. Gradient luôn cùng shape với tham số. Gradient checking để kiểm tra code tự viết.
6. Một vòng học: forward → loss → backward → cập nhật. `mini_nn` đã tự học được XOR và hai mặt trăng.
7. Sigmoid nhiều lớp → gradient biến mất; ReLU giữ gradient ổn định.

```text
                       Backpropagation
                              │
     ┌────────────────────────┼─────────────────────────┐
  Ý tưởng                4 công thức                 Kiểm tra & bẫy
  chia trách nhiệm       dZ_ra = (P − Y)/n            gradient check < 1e-7
  ngược dây chuyền       dW = Aᵀ @ dZ                 cùng shape với tham số
  = quy tắc chuỗi        db = Σ dZ                    sigmoid sâu → vanishing
                         dZ_trước = dZ@Wᵀ ⊙ f'        ReLU → gradient ổn định
```

---

## 12. Bài tập

1. **Tính tay:** với mạng ở mục 3 nhưng khách hàng **trả nợ tốt** (y = 0), cùng x = [1,0; 0,5]. Tính dz₂, dW₂, db₂, dh, dz₁, dW₁. So sánh dấu với trường hợp y = 1.
2. **Tính tay:** cùng mạng, khách x = [−1; −0,5], y = 1 (bài tập 2 của bài 3.3: cả hai nơ-ron ẩn đều tắt). Tính dW₂ và dW₁. Vì sao dW₁ bằng 0?
3. **Tìm lỗi:** đoạn code sau chạy không báo lỗi nhưng mạng học rất kém. Dùng `grad_check` để tìm lỗi và sửa.
```python
def backward_loi(y, params, cache):
    so_lop = len(params) // 2; n = len(y); grads = {}
    dZ = (cache[f"A{so_lop}"] - y.reshape(-1, 1)) / n
    for i in range(so_lop, 0, -1):
        grads[f"W{i}"] = cache[f"A{i-1}"].T @ dZ
        grads[f"b{i}"] = dZ.sum(axis=0)
        if i > 1:
            dZ = dZ @ params[f"W{i}"].T
    return grads
```
4. Huấn luyện XOR ở mục 7.1 với `lr = 0.05` và `lr = 5`. In loss sau 5000 epoch. Nhận xét.
5. **Thử thách:** dữ liệu ung thư vú (bài 3.1, mục 6). Dùng `mini_nn` với mạng [30, 16, 1], chuẩn hóa dữ liệu, lr = 0,1, 2000 epoch. So accuracy test với Perceptron (0,965) và Logistic Regression (0,982). Vẽ đường loss train.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. Forward không đổi: p = 0,5963. dz₂ = p − y = **+0,5963**. dW₂ = [0,7×0,5963; 0,2×0,5963] = **[0,4174; 0,1193]**; db₂ = **0,5963**. dh = [0,6×0,5963; −0,4×0,5963] = **[0,3578; −0,2385]**. Cả hai nơ-ron bật nên dz₁ = dh. dW₁ = [[0,3578; −0,2385], [0,1789; −0,1193]]. **Mọi dấu đều đảo ngược** so với y = 1: lần này mạng cần **giảm** p, nên mọi trọng số bị đẩy theo hướng ngược lại.
2. h = [0; 0], p = σ(0,05) ≈ 0,5125, dz₂ = 0,5125 − 1 = −0,4875. dW₂ = h × dz₂ = **[0; 0]** (đầu vào của W₂ là h = 0). db₂ = −0,4875: chỉ bias lớp ra được học. dh = [0,6×(−0,4875); −0,4×(−0,4875)] = [−0,2925; 0,195], nhưng z₁ = [−0,5; ≈0] ≤ 0 nên ReLU' = 0 → dz₁ = **[0; 0]** → dW₁ = **0**. Nơ-ron ReLU tắt thì **chặn hoàn toàn** gradient: các trọng số phía trước không học được gì từ mẫu này. Nếu một nơ-ron tắt với **mọi** mẫu, nó "chết" vĩnh viễn (dying ReLU, bài 3.2).
3. Lỗi: thiếu bước nhân **đạo hàm ReLU** khi truyền ngược (công thức 4). Gradient check báo W1, b1, W2, b2 có sai lệch rất lớn (khoảng 0,4–0,7), còn W3, b3 vẫn đúng (khoảng 1e-11) (vì lớp cuối không đi qua ReLU nào). Sửa:
```python
        if i > 1:
            dA = dZ @ params[f"W{i}"].T
            dZ = dA * (cache[f"Z{i-1}"] > 0)     # thêm đạo hàm ReLU
```
   Bài học: code sai **vẫn chạy**, chỉ gradient check mới bắt được.
4. Kết quả mẫu sau 5000 epoch:
   - `lr = 0.05`: loss **0,0086**, dự đoán [0,014; 0,997; 0,997; 0,014]. Đúng bằng loss của lr = 0,5 ở epoch 500: lr nhỏ 10 lần thì cần **gấp 10 lần** số epoch.
   - `lr = 5`: loss **0,6931** (= ln 2), dự đoán [0,5; 0,5; 0,5; 0,5]. Bước nhảy quá dài ở những epoch đầu đẩy z của mọi nơ-ron ReLU xuống âm, **tất cả nơ-ron ẩn chết** (dying ReLU, bài 3.2). Mạng chỉ còn bias lớp ra, đoán 50% cho mọi mẫu, và không bao giờ hồi phục.
   Bài 3.5 sẽ dạy cách chọn lr và các optimizer giúp việc này dễ hơn.
5. Code:
```python
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

d = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.2, random_state=42, stratify=d.target)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

params = khoi_tao([30, 16, 1]); ls = []
for epoch in range(2000):
    P, cache = forward(Xtr, params); ls.append(log_loss(P.ravel(), ytr))
    grads = backward(ytr, params, cache)
    for k in params: params[k] -= 0.1 * grads[k]
print(((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean())
plt.plot(ls); plt.xlabel("Epoch"); plt.ylabel("Loss train"); plt.show()
```
   Kết quả mẫu: accuracy test **0,956**, thấp hơn một chút so với Perceptron (0,965) và Logistic Regression (0,982). Với 114 mẫu test, chênh 1–3 mẫu đoán sai là chuyện bình thường. Dữ liệu này gần như tách được tuyến tính (bài 3.1), nên mạng nơ-ron **không có nhiều lợi thế**. Mạng nơ-ron chỉ thật sự vượt trội khi quan hệ trong dữ liệu phức tạp (ảnh, âm thanh, văn bản).

---

## 13. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Backpropagation làm gì? | Tính gradient của loss theo mọi tham số, đi ngược từ lớp ra về lớp vào. |
| Backprop dựa trên quy tắc toán nào? | Quy tắc chuỗi: đạo hàm hàm lồng nhau = tích đạo hàm từng tầng. |
| ∂L/∂z ở lớp ra với sigmoid + log loss? | p − y. |
| dW của một lớp tính thế nào? | A_trướcᵀ @ dZ (đầu vào chuyển vị nhân gradient đầu ra). |
| Gradient truyền ngược về lớp trước? | dZ_trước = (dZ @ Wᵀ) ⊙ f'(Z_trước). |
| Mẹo kiểm tra shape của gradient? | Gradient luôn cùng shape với tham số tương ứng. |
| Gradient checking dùng công thức nào? | (L(w+ε) − L(w−ε)) / 2ε; sai lệch tương đối < 1e-7 là đúng. |
| Nơ-ron ReLU tắt (z ≤ 0) ảnh hưởng gì tới gradient? | Chặn hoàn toàn: gradient phía trước nó bằng 0. |
| Vì sao sigmoid gây vanishing gradient? | Đạo hàm ≤ 0,25, nhân qua nhiều lớp thì gradient teo về gần 0. |
| Bốn bước của một vòng học? | Forward → tính loss → backward → cập nhật tham số. |

**Bài tiếp theo:** 3.5 – Loss, Optimizer (SGD, Momentum, Adam), Learning Rate: học nhanh hơn, ổn định hơn.
