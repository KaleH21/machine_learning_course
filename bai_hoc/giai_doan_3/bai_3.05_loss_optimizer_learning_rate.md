# Bài 3.5 – Loss, Optimizer (SGD, Momentum, Adam), Learning Rate

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *Mô phỏng phỏng vấn*

## 🎯 Sau bài này bạn sẽ

- Chọn đúng **hàm loss** cho hồi quy, phân loại nhị phân, phân loại nhiều lớp, và giải thích được vì sao phân loại không dùng MSE.
- Hiểu 3 optimizer quan trọng: **SGD**, **Momentum**, **Adam**: công thức, trực giác, khi nào dùng.
- Thêm các optimizer vào `mini_nn` và so sánh chúng trên cùng một bài toán.
- Biết learning rate quá lớn / quá nhỏ trông như thế nào, và biết cách **giảm learning rate theo thời gian**.
- **Đọc biểu đồ loss** để chẩn đoán: học tốt, lr quá lớn, lr quá nhỏ, overfitting.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 3 (phỏng vấn, các hàm loss, các optimizer).
- **Buổi 2:** Mục 4 → 10 (code optimizer, learning rate, đọc biểu đồ loss, bài tập).

---

## 1. Mô phỏng phỏng vấn 🎤

Bạn đang phỏng vấn vị trí **Junior ML Engineer**. Người phỏng vấn hỏi ba câu:

> **Câu 1:** "Với bài toán phân loại, vì sao ta dùng Cross-Entropy mà không dùng MSE như hồi quy?"
>
> **Câu 2:** "Bạn vừa huấn luyện một mạng nơ-ron, loss tăng vọt lên `nan` sau vài epoch. Bạn kiểm tra gì đầu tiên?"
>
> **Câu 3:** "Adam và SGD, bạn chọn cái nào? Vì sao?"

Hãy viết câu trả lời của bạn ra giấy (mỗi câu 2–3 dòng). Cuối bài (mục 7) có câu trả lời mẫu để so sánh. Đọc bài xong, bạn sẽ trả lời tốt hơn nhiều.

---

## 2. Hàm loss: đo "mức độ sai"

### 2.1. Nhắc lại

**Loss function (Hàm mất mát)** cho ra **một con số** đo mức độ sai của mô hình. Huấn luyện = tìm trọng số làm con số đó nhỏ nhất (bài 1.9, 2.2). Chọn loss nào quyết định mô hình **cố gắng giỏi ở điều gì**.

### 2.2. Bảng chọn loss

| Bài toán | Lớp ra | Loss | Công thức (1 mẫu) |
|---|---|---|---|
| Hồi quy | Không có hàm kích hoạt | **MSE** | (ŷ − y)² |
| Hồi quy có nhiều ngoại lai | Không có hàm kích hoạt | **MAE** hoặc **Huber** | \|ŷ − y\| |
| Phân loại nhị phân | Sigmoid | **Binary Cross-Entropy** (= Log Loss, bài 2.4) | −[y·log(p) + (1−y)·log(1−p)] |
| Phân loại nhiều lớp | Softmax | **Categorical Cross-Entropy** | −log(p của lớp đúng) |

- **MSE** phạt nặng sai số lớn (bình phương). **MAE** phạt đều, nên ít bị ngoại lai kéo lệch (bài 2.3).
- **Huber loss**: giống MSE khi sai số nhỏ, giống MAE khi sai số lớn. Lấy ưu điểm của cả hai.

### 2.3. Categorical Cross-Entropy: tính tay

Ví dụ softmax ở bài 3.2: bình luận có xác suất [tích cực, trung lập, tiêu cực] = [0,659; 0,242; 0,099].

| Nhãn thật | Loss = −log(p lớp đúng) | Nhận xét |
|---|---|---|
| Tích cực | −log(0,659) = **0,417** | Đoán đúng, khá tự tin |
| Trung lập | −log(0,242) = **1,419** | Đoán sai |
| Tiêu cực | −log(0,099) = **2,313** | Sai nặng: lớp đúng bị cho xác suất thấp nhất |

**Nhãn one-hot:** nhãn "tích cực" viết thành vector [1, 0, 0]. Công thức đầy đủ −Σ yᵢ·log(pᵢ) chỉ giữ lại đúng một số hạng (của lớp đúng). Binary Cross-Entropy chính là trường hợp 2 lớp.

**Gradient** ở lớp ra (softmax + cross-entropy), giống hệt "phép màu" sigmoid + log loss ở bài 3.4:

```text
  ∂L/∂z = p − y_onehot = [0,659 − 1; 0,242 − 0; 0,099 − 0] = [−0,341; 0,242; 0,099]
```

Logit của lớp đúng bị đẩy **lên**, logit của các lớp sai bị đẩy **xuống**, tỉ lệ với xác suất mà mô hình đang cho chúng.

### 2.4. Vì sao phân loại không dùng MSE?

Cùng một nơ-ron ra sigmoid, nhãn thật y = 1. So sánh gradient theo z (giá trị trước sigmoid) của hai loss:

- MSE: L = (p − 1)². Theo quy tắc chuỗi, ∂L/∂z = 2(p − 1) × **p(1 − p)**.
- Cross-Entropy: ∂L/∂z = **p − 1** (bài 3.4).

```python
import numpy as np
def sigmoid(z): return 1 / (1 + np.exp(-z))

y = 1
for z in [-4.0, 0.0, 2.0]:
    p = sigmoid(z)
    grad_mse = 2 * (p - y) * p * (1 - p)
    grad_ce = p - y
    print(f"z={z:>4} p={p:.3f} | MSE: loss={(p-y)**2:.3f} grad={grad_mse:.4f} | CE: loss={-np.log(p):.3f} grad={grad_ce:.4f}")
```

**Kết quả mẫu:**

```text
z=-4.0 p=0.018 | MSE: loss=0.964 grad=-0.0347 | CE: loss=4.018 grad=-0.9820
z= 0.0 p=0.500 | MSE: loss=0.250 grad=-0.2500 | CE: loss=0.693 grad=-0.5000
z= 2.0 p=0.881 | MSE: loss=0.014 grad=-0.0250 | CE: loss=0.127 grad=-0.1192
```

**Đọc kết quả (dòng đầu là quan trọng nhất):** khi mô hình **tự tin mà sai** (p = 0,018 trong khi thật là 1):
- MSE cho gradient chỉ **−0,035**: gần như không học. Nguyên nhân là thừa số p(1 − p) ≈ 0,018 "bóp nghẹt" gradient khi sigmoid bão hòa.
- Cross-Entropy cho gradient **−0,982**: lớn gấp khoảng **28 lần**. Sai càng nặng, học càng mạnh.

Đây là câu trả lời cho **Câu 1** phỏng vấn: Cross-Entropy phạt rất nặng sự tự tin sai (bài 2.4), và khi đi cùng sigmoid/softmax thì gradient có dạng đơn giản **p − y**, không bị bóp nghẹt.

---

## 3. Optimizer: cách đi xuống dốc

### 3.1. Optimizer là gì?

Backprop (bài 3.4) cho ta **gradient**: hướng dốc nhất. **Optimizer (Bộ tối ưu)** quyết định **bước đi như thế nào** dựa trên gradient đó.

```text
  Backprop: "Dốc đang nghiêng về hướng này, độ dốc bằng chừng này."
  Optimizer: "Vậy tôi bước bao xa, theo hướng nào, có nhớ các bước trước không."
```

### 3.2. Vấn đề: thung lũng hẹp

Mặt loss thật thường giống một **thung lũng hẹp và dài**: rất dốc theo chiều ngang, rất thoải theo chiều dọc. Ví dụ đồ chơi với 2 trọng số:

```text
  L(w₁, w₂) = 0,5 × (w₁² + 50·w₂²)     điểm thấp nhất: (0, 0)     xuất phát: (−10, 1)
```

Theo hướng w₂, mặt loss dốc gấp **50 lần** hướng w₁.

```text
  w₂ ▲        Gradient Descent thường (SGD):
     │   ╲╱╲╱╲╱╲╱╲╱╲╱╲___●        dao động qua lại theo hướng dốc (w₂),
   0 ┼─────────────────────►     nhích rất chậm theo hướng thoải (w₁)
     │  xuất phát         đích
```

- Learning rate **lớn**: bước quá đà theo hướng dốc, dao động, thậm chí nổ.
- Learning rate **nhỏ**: an toàn nhưng đi theo hướng thoải **cực chậm**.
- Với SGD, một learning rate chung **không thể** hợp với cả hai hướng.

### 3.3. SGD (Stochastic Gradient Descent)

```text
  w ← w − η · g
```

| Ký hiệu | Ý nghĩa |
|---|---|
| w | Tham số (trọng số hoặc bias) |
| η | Learning rate |
| g | Gradient của loss theo w (từ backprop) |

Đây chính là Gradient Descent của bài 1.9. Chữ "Stochastic" (ngẫu nhiên) xuất hiện khi mỗi bước chỉ dùng **một phần dữ liệu** (mini-batch, bài 3.6). Trong thư viện, "SGD" là tên gọi chung cho công thức cập nhật này.

### 3.4. Momentum: quả bóng lăn có quán tính

**Ví von:** thả một quả bóng nặng xuống thung lũng. Nó không đổi hướng ngay theo từng gờ đá nhỏ, mà **tích lũy vận tốc** theo hướng dốc chung. Theo hướng dao động qua lại, các lực trái chiều **triệt tiêu nhau**. Theo hướng thoải nhưng đều, vận tốc **cộng dồn**, đi nhanh dần.

```text
  v ← β · v + g          (vận tốc = quán tính cũ + gradient mới)
  w ← w − η · v
```

| Ký hiệu | Ý nghĩa |
|---|---|
| v | "Vận tốc": tổng có trọng số của các gradient gần đây. Bắt đầu bằng 0 |
| β (bê-ta) | Hệ số quán tính, thường **0,9**: giữ 90% vận tốc cũ |

**Tính thử:** gradient theo một hướng luôn bằng 1 qua nhiều bước, β = 0,9:
- Bước 1: v = 0 + 1 = 1
- Bước 2: v = 0,9 + 1 = 1,9
- Bước 3: v = 1,71 + 1 = 2,71
- ... dần tiến tới 1 / (1 − 0,9) = **10**.

Theo hướng đều, Momentum đi nhanh hơn SGD tới **10 lần**. Nếu gradient đổi dấu liên tục (+1, −1, +1...), v dao động quanh 0,5 và −0,5: dao động bị **giảm bớt**.

### 3.5. Adam: mỗi tham số một learning rate riêng

**Adam (Adaptive Moment Estimation)** kết hợp hai ý tưởng:
1. **Momentum** (trung bình của gradient), ký hiệu m.
2. **RMSProp** (trung bình của **bình phương** gradient), ký hiệu s: tham số nào có gradient thường xuyên lớn thì bước **nhỏ lại**, gradient nhỏ thì bước **lớn lên**.

```text
  m ← β₁·m + (1 − β₁)·g          trung bình gradient          (β₁ = 0,9)
  s ← β₂·s + (1 − β₂)·g²         trung bình bình phương        (β₂ = 0,999)
  m̂ = m / (1 − β₁ᵗ),  ŝ = s / (1 − β₂ᵗ)                       hiệu chỉnh lúc đầu (t = số bước)
  w ← w − η · m̂ / (√ŝ + ε)                                     (ε = 1e-8, tránh chia 0)
```

| Ký hiệu | Ý nghĩa |
|---|---|
| m | Hướng đi trung bình (giống vận tốc của Momentum) |
| s | Độ lớn trung bình của gradient (bình phương) |
| m̂, ŝ | Bản đã hiệu chỉnh: vì m, s bắt đầu từ 0, các bước đầu chúng bị nhỏ hơn thực tế, nên chia cho (1 − βᵗ) để bù |
| √ŝ | "Thang đo" của gradient theo từng tham số |
| ε | Số rất nhỏ để không chia cho 0 |

**Tính tay bước đầu tiên** (t = 1), gradient g bất kỳ:
- m = 0,1·g → m̂ = 0,1·g / (1 − 0,9) = **g**
- s = 0,001·g² → ŝ = 0,001·g² / (1 − 0,999) = **g²**
- Bước đi = η · g / √(g²) = η · g / |g| = **η × (dấu của g)**

**Điều thú vị:** bước đầu tiên của Adam có độ dài **đúng bằng η**, bất kể gradient lớn hay nhỏ. Adam "chuẩn hóa" độ lớn gradient cho từng tham số. Vì vậy hướng dốc (w₂) và hướng thoải (w₁) trong thung lũng hẹp được đi với bước gần như **bằng nhau**.

### 3.6. Thí nghiệm trên thung lũng hẹp

Mỗi optimizer thử nhiều learning rate. Đếm số bước để loss < 0,001.

```python
def L(w):    return 0.5 * (w[0]**2 + 50 * w[1]**2)
def grad(w): return np.array([w[0], 50 * w[1]])

def chay(ten, lr, so_buoc=500):
    w = np.array([-10.0, 1.0]); v = np.zeros(2); m = np.zeros(2); s = np.zeros(2)
    for t in range(1, so_buoc + 1):
        g = grad(w)
        if ten == "SGD":
            w = w - lr * g
        elif ten == "Momentum":
            v = 0.9 * v + g
            w = w - lr * v
        else:                                              # Adam
            m = 0.9 * m + 0.1 * g
            s = 0.999 * s + 0.001 * g**2
            w = w - lr * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        if not np.isfinite(L(w)) or L(w) > 1e8:
            return "nổ"
        if L(w) < 1e-3:
            return t
    return "chưa tới"

for ten, cac_lr in [("SGD", [0.01, 0.02, 0.039, 0.05]),
                    ("Momentum", [0.002, 0.01, 0.04, 0.1]),
                    ("Adam", [0.05, 0.2, 0.5, 2.0])]:
    print(ten, {lr: chay(ten, lr) for lr in cac_lr})
```

**Kết quả mẫu:**

```text
SGD {0.01: 'chưa tới', 0.02: 268, 0.039: 137, 0.05: 'nổ'}
Momentum {0.002: 217, 0.01: 91, 0.04: 72, 0.1: 'nổ'}
Adam {0.05: 'chưa tới', 0.2: 85, 0.5: 80, 2.0: 76}
```

**Đọc kết quả:**
- **SGD:** tốt nhất 137 bước, và chỉ chạy được trong khoảng lr **rất hẹp** (0,02 đến 0,039). Lr = 0,04 trở lên là dao động mãi hoặc nổ: bước theo hướng dốc w₂ quá đà.
- **Momentum:** nhanh gần **gấp đôi** SGD (72–91 bước), trong một khoảng lr rộng hơn.
- **Adam:** khoảng 80 bước, và **chạy tốt với lr từ 0,2 đến 2** (gấp 10 lần). Adam ít nhạy cảm với việc chọn lr. Đây là lý do nó là lựa chọn mặc định phổ biến nhất.

> **Bài học:** không có optimizer nào "thắng tuyệt đối". Momentum và Adam giúp đi nhanh hơn trong thung lũng hẹp, và Adam đặc biệt **dễ dùng** vì không cần chọn lr quá chính xác.

---

## 4. Thêm optimizer vào `mini_nn`

### 4.1. Code

Dùng lại `khoi_tao`, `forward`, `log_loss`, `backward` của bài 3.4. Thêm 3 class optimizer với cùng một hàm `step()`:

```python
class SGD:
    def __init__(self, lr=0.1):
        self.lr = lr
    def step(self, params, grads):
        for k in params:
            params[k] -= self.lr * grads[k]

class Momentum:
    def __init__(self, lr=0.1, beta=0.9):
        self.lr, self.beta = lr, beta
        self.v = {}                                           # vận tốc riêng cho từng tham số
    def step(self, params, grads):
        for k in params:
            self.v[k] = self.beta * self.v.get(k, 0) + grads[k]
            params[k] -= self.lr * self.v[k]

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m, self.s, self.t = {}, {}, 0
    def step(self, params, grads):
        self.t += 1                                           # đếm số bước để hiệu chỉnh
        for k in params:
            self.m[k] = self.b1 * self.m.get(k, 0) + (1 - self.b1) * grads[k]
            self.s[k] = self.b2 * self.s.get(k, 0) + (1 - self.b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            s_hat = self.s[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(s_hat) + self.eps)

def huan_luyen(X, y, kich_thuoc, optimizer, n_epochs, seed=42):
    params = khoi_tao(kich_thuoc, seed)
    lich_su = []
    for epoch in range(n_epochs):
        P, cache = forward(X, params)                         # 1. forward
        lich_su.append(log_loss(P.ravel(), y))                # 2. loss
        grads = backward(y, params, cache)                    # 3. backward
        optimizer.step(params, grads)                         # 4. optimizer cập nhật
    return params, lich_su
```

Để ý: `huan_luyen` **không quan tâm** optimizer bên trong làm gì, chỉ gọi `optimizer.step()`. PyTorch cũng thiết kế y như vậy (bài 3.9: `optimizer.step()`).

### 4.2. So sánh trên dữ liệu hai mặt trăng

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

for ten, opt in [("SGD lr=0.5", SGD(0.5)), ("Momentum lr=0.05", Momentum(0.05)), ("Adam lr=0.01", Adam(0.01))]:
    params, ls = huan_luyen(Xtr, ytr, [2, 16, 16, 1], opt, n_epochs=300)
    acc = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
    print(f"{ten:<17} loss ở epoch 0/10/50/100/299: {[round(ls[i], 3) for i in [0, 10, 50, 100, 299]]} | acc test {acc:.2f}")
```

**Kết quả mẫu:**

```text
SGD lr=0.5        loss ở epoch 0/10/50/100/299: [0.616, 0.288, 0.255, 0.181, 0.066] | acc test 0.99
Momentum lr=0.05  loss ở epoch 0/10/50/100/299: [0.616, 0.348, 0.252, 0.235, 0.06] | acc test 0.98
Adam lr=0.01      loss ở epoch 0/10/50/100/299: [0.616, 0.39, 0.221, 0.072, 0.028] | acc test 0.99
```

**Đọc kết quả:**
- Cả ba đều đạt khoảng 98–99%. Trên bài toán dễ, optimizer nào cũng tới đích.
- **Momentum lr = 0,05** đi gần giống **SGD lr = 0,5**: vì Momentum (β = 0,9) "khuếch đại" bước lên tối đa khoảng 10 lần. **Đổi optimizer thì phải chọn lại lr.**
- **Adam** có loss thấp nhất sau 300 epoch (0,028).

---

## 5. Learning rate: siêu tham số quan trọng nhất

### 5.1. Quét learning rate

```python
for lr in [0.01, 0.5, 3, 10]:
    params, ls = huan_luyen(Xtr, ytr, [2, 16, 16, 1], SGD(lr), n_epochs=300)
    acc = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
    print(f"SGD lr={lr:<5} loss 0/10/50/100/200/299: {[round(ls[i], 2) for i in [0, 10, 50, 100, 200, 299]]} "
          f"| loss cao nhất {max(ls):.2f} | acc {acc:.2f}")
```

**Kết quả mẫu** (lr = 10 có kèm cảnh báo `overflow`):

```text
SGD lr=0.01  loss 0/10/50/100/200/299: [0.62, 0.6, 0.53, 0.45, 0.36, 0.32] | loss cao nhất 0.62 | acc 0.86
SGD lr=0.5   loss 0/10/50/100/200/299: [0.62, 0.29, 0.25, 0.18, 0.08, 0.07] | loss cao nhất 0.62 | acc 0.99
SGD lr=3     loss 0/10/50/100/200/299: [0.62, 0.41, 0.31, 0.31, 0.08, 0.05] | loss cao nhất 3.08 | acc 0.98
SGD lr=10    loss 0/10/50/100/200/299: [0.62, 1.06, 1.06, 1.06, 1.06, 1.02] | loss cao nhất 14.30 | acc 0.43
```

| lr | Hiện tượng | Đánh giá |
|---|---|---|
| 0,01 | Loss giảm đều nhưng **rất chậm**, 300 epoch chưa học xong | Quá nhỏ |
| 0,5 | Giảm nhanh, mượt | Vừa |
| 3 | Có lúc loss **vọt lên 3,08** rồi mới giảm lại. Kết quả cuối vẫn ổn nhưng rất mạo hiểm | Hơi lớn |
| 10 | Loss vọt lên 14 rồi **kẹt ở 1,06**, accuracy 43% (tệ hơn đoán bừa) | Quá lớn: nổ, nhiều nơ-ron ReLU chết |

Đây là câu trả lời cho **Câu 2** phỏng vấn: loss thành `nan` thì **kiểm tra learning rate đầu tiên** (giảm 10 lần rồi chạy lại), sau đó mới kiểm tra dữ liệu (có `nan`, có chuẩn hóa chưa) và code loss (có `clip`/log(0) không).

### 5.2. Adam cũng cần chọn lr

```python
for lr in [0.0001, 0.001, 0.01, 0.1, 1.0]:
    params, ls = huan_luyen(Xtr, ytr, [2, 16, 16, 1], Adam(lr), n_epochs=300)
    acc = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
    print(f"Adam lr={lr:<6} loss cuối {ls[-1]:.3f} | acc {acc:.2f}")
```

**Kết quả mẫu:**

```text
Adam lr=0.0001 loss cuối 0.522 | acc 0.83
Adam lr=0.001  loss cuối 0.241 | acc 0.86
Adam lr=0.01   loss cuối 0.028 | acc 0.99
Adam lr=0.1    loss cuối 0.015 | acc 0.97
Adam lr=1.0    loss cuối 0.324 | acc 0.86
```

- Adam ít nhạy hơn SGD, nhưng lr quá lớn (1,0) hay quá nhỏ (0,0001) vẫn hỏng.
- **lr = 0,001** là giá trị mặc định của Adam trong PyTorch. Nó an toàn cho mạng lớn, nhưng với mạng nhỏ, dữ liệu ít như ở đây thì hơi chậm (300 epoch chưa đủ). **Mặc định không có nghĩa là tốt nhất.**

**Giá trị khởi đầu hay dùng:**

| Optimizer | lr khởi đầu |
|---|---|
| SGD + Momentum | 0,01 hoặc 0,1 |
| Adam | 0,001 (thử thêm 0,0003 và 0,003) |

Thử theo **thang log** (gấp 3 hoặc gấp 10 mỗi lần), giống tinh chỉnh siêu tham số ở bài 2.18.

### 5.3. Giảm learning rate theo thời gian (LR schedule)

**Ví von:** tìm nhà trong một khu phố lạ. Lúc đầu đi xe máy (bước dài) để đến đúng phường. Gần tới nơi thì đi bộ (bước ngắn) để tìm đúng số nhà.

Hai cách phổ biến:

| Cách | Công thức | Ví dụ (lr đầu = 0,01, tổng 100 epoch) |
|---|---|---|
| **Step decay** (giảm theo bậc) | Nhân lr với γ sau mỗi k epoch | Giảm một nửa mỗi 30 epoch: 0,01 → 0,005 (epoch 30) → 0,0025 (epoch 60) |
| **Cosine** | lr_t = lr_min + ½·(lr_max − lr_min)·(1 + cos(π·t/T)) | t = 0: 0,01; t = 50: 0,005; t = 100: 0 (với lr_min = 0) |

```python
import matplotlib.pyplot as plt

T, lr_max = 100, 0.01
t = np.arange(T + 1)
lr_step = lr_max * 0.5 ** (t // 30)                          # giảm một nửa mỗi 30 epoch
lr_cos = 0.5 * lr_max * (1 + np.cos(np.pi * t / T))          # cosine về 0
plt.plot(t, lr_step, label="Step decay"); plt.plot(t, lr_cos, label="Cosine")
plt.xlabel("Epoch"); plt.ylabel("Learning rate"); plt.legend(); plt.show()
print(lr_cos[[0, 50, 100]].round(4))
```

**Kết quả mẫu:**

```text
[0.01  0.005 0.   ]
```

PyTorch có sẵn các schedule này trong `torch.optim.lr_scheduler` (bài 3.9). Với các mô hình lớn, người ta còn thêm **warmup**: vài trăm bước đầu tăng dần lr từ 0 lên lr_max, tránh nổ khi trọng số còn ngẫu nhiên.

---

## 6. Đọc biểu đồ loss: "điện tâm đồ" của mô hình

Từ nay, **mọi** lần huấn luyện đều phải vẽ loss theo epoch, cho **cả train lẫn validation** (bài 1.11).

### 6.1. Bốn dạng điển hình

```text
 (A) Học tốt             (B) lr quá lớn           (C) lr quá nhỏ           (D) Overfitting
 loss                    loss                     loss                     loss
  │╲                      │  ╱╲  ╱╲ ↗ nan          │‾‾‾‾╲___                │╲         ___── val
  │ ╲                     │╲╱  ╲╱                  │        ‾‾‾‾╲___        │ ╲___──‾‾
  │  ╲___                 │                        │                ‾‾‾     │  ╲╲___
  │      ‾‾‾‾────         │                        │  (vẫn đang giảm)       │       ‾‾‾──── train
  └──────────► epoch      └──────────► epoch       └──────────► epoch       └──────────► epoch
  Giảm nhanh, rồi          Răng cưa, vọt lên,       Giảm đều nhưng rất       Train giảm mãi,
  thoải dần                có thể ra nan            chậm                      val giảm rồi TĂNG
```

| Dạng | Chẩn đoán | Cách sửa |
|---|---|---|
| A | Học tốt | Không cần sửa. Có thể thử chạy thêm epoch |
| B | lr quá lớn | Giảm lr 3–10 lần; kiểm tra dữ liệu đã chuẩn hóa chưa |
| C | lr quá nhỏ (hoặc mô hình quá nhỏ) | Tăng lr; dùng Adam; tăng số epoch |
| D | Overfitting | Dừng sớm, Dropout, weight decay, thêm dữ liệu (bài 3.7) |

### 6.2. Thí nghiệm: dạng D (overfitting)

Dữ liệu ít (150 mẫu train), nhiều nhiễu, mạng to (64 – 64), huấn luyện lâu:

```python
X, y = make_moons(n_samples=300, noise=0.35, random_state=0)
Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.5, random_state=0)

params = khoi_tao([2, 64, 64, 1]); opt = Adam(0.01)
loss_train, loss_val = [], []
for epoch in range(2001):
    P, cache = forward(Xtr, params)
    loss_train.append(log_loss(P.ravel(), ytr))
    loss_val.append(log_loss(forward(Xval, params)[0].ravel(), yval))   # chỉ forward, KHÔNG học từ val
    opt.step(params, backward(ytr, params, cache))

for i in [0, 30, 100, 500, 2000]:
    print(f"epoch {i:>4} | train {loss_train[i]:.3f} | val {loss_val[i]:.3f}")
print("Val loss thấp nhất ở epoch", int(np.argmin(loss_val)))

plt.plot(loss_train, label="train"); plt.plot(loss_val, label="validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.show()
```

**Kết quả mẫu:**

```text
epoch    0 | train 1.033 | val 0.899
epoch   30 | train 0.264 | val 0.228
epoch  100 | train 0.147 | val 0.367
epoch  500 | train 0.031 | val 0.946
epoch 2000 | train 0.005 | val 1.518
Val loss thấp nhất ở epoch 30
```

**Đọc kết quả:**
- Train loss giảm mãi về gần 0: mạng **học thuộc** 150 mẫu train, kể cả nhiễu.
- Val loss thấp nhất ở **epoch 30** (0,228), sau đó **tăng liên tục** lên 1,518. Mô hình ở epoch 2000 **tệ hơn nhiều** mô hình ở epoch 30, dù train loss đẹp hơn.
- Nếu chỉ nhìn train loss, bạn sẽ tưởng mô hình ngày càng tốt. **Luôn vẽ cả validation.** Bài 3.7 sẽ dùng chính thí nghiệm này để thử các cách chống overfitting.

---

## 7. Câu trả lời mẫu cho buổi phỏng vấn

> **Câu 1 (Cross-Entropy vs MSE):** "Cross-Entropy phạt rất nặng khi mô hình tự tin mà sai. Khi đi với sigmoid/softmax, gradient ở lớp ra có dạng p − y, nên càng sai càng học mạnh. MSE với sigmoid thì gradient bị nhân thêm p(1 − p), gần 0 khi sigmoid bão hòa, nên mô hình sai nặng mà gần như không học."
>
> **Câu 2 (loss thành nan):** "Đầu tiên giảm learning rate 10 lần và chạy lại. Nếu vẫn lỗi, kiểm tra dữ liệu có nan/inf không, đã chuẩn hóa chưa, và code loss có log(0) không. Có thể thêm gradient clipping."
>
> **Câu 3 (Adam vs SGD):** "Adam là lựa chọn mặc định tốt: hội tụ nhanh và ít nhạy với lr, phù hợp khi thử nghiệm nhanh. SGD + Momentum, kèm lr schedule được tinh chỉnh tốt, đôi khi cho kết quả tổng quát hóa tốt hơn, ví dụ khi huấn luyện CNN cho ảnh. Em sẽ bắt đầu bằng Adam lr = 1e-3, rồi so sánh nếu có thời gian."

---

## 8. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Dùng MSE cho phân loại | Mô hình học rất chậm khi đoán sai tự tin | Dùng Cross-Entropy |
| Đổi optimizer mà giữ nguyên lr | Đổi SGD lr = 0,5 sang Adam lr = 0,5 → loss nổ | Mỗi optimizer có khoảng lr riêng (mục 5.2) |
| Chỉ nhìn train loss | Train loss đẹp nhưng dự đoán thực tế tệ | Luôn vẽ cả validation loss |
| Tin "Adam luôn tốt nhất" | Adam với lr sai vẫn hỏng | Vẫn phải thử vài lr theo thang log |
| Không chuẩn hóa dữ liệu | Phải dùng lr rất nhỏ, loss dao động | Chuẩn hóa (bài 1.11, 1.9 bài tập 4) |
| Chọn lr dựa trên test set | Kết quả test "đẹp" giả tạo | Chọn lr bằng validation, test chỉ dùng 1 lần (bài 2.17) |

---

## 9. Ứng dụng trong thực tế

- **Mô hình ngôn ngữ lớn (LLM):** gần như đều huấn luyện bằng **AdamW** (Adam + weight decay đúng cách, bài 3.7) với warmup + cosine schedule. Chọn sai lr có thể làm hỏng một lần huấn luyện tốn hàng triệu đô la, nên người ta thử lr trên mô hình nhỏ trước.
- **Phân loại ảnh (CV):** nhiều mô hình kinh điển như ResNet (bài CV2.3) được huấn luyện bằng SGD + Momentum 0,9 và step decay.
- **Hệ thống gợi ý (thương mại điện tử):** dữ liệu thưa (mỗi khách chỉ mua vài món trong hàng triệu món). Optimizer thích ứng như Adam giúp các tham số hiếm khi có gradient vẫn được học đủ nhanh.

---

## 10. Tóm tắt

1. Hồi quy → MSE (hoặc MAE/Huber); nhị phân → Binary CE; nhiều lớp → Categorical CE.
2. Cross-Entropy + sigmoid/softmax: gradient = p − y, không bị bóp nghẹt như MSE.
3. SGD: w ← w − η·g. Đơn giản, nhưng khó với thung lũng hẹp.
4. Momentum: tích lũy vận tốc (β = 0,9), giảm dao động, đi nhanh theo hướng đều.
5. Adam: momentum + chia cho độ lớn gradient từng tham số. Mặc định lr = 0,001, ít nhạy với lr.
6. lr quá lớn → răng cưa/nan; quá nhỏ → chậm. Thử theo thang log; giảm lr dần theo thời gian.
7. Luôn vẽ train + validation loss. Val tăng trong khi train giảm = overfitting.

```text
                     Huấn luyện tốt
                           │
      ┌────────────────────┼──────────────────────┐
    Loss                Optimizer              Learning rate
    hồi quy: MSE        SGD: w −= η·g          quá lớn: nổ, nan
    nhị phân: BCE       Momentum: quán tính    quá nhỏ: chậm
    nhiều lớp: CE       Adam: thích ứng        thang log, schedule
    grad = p − y        lr mặc định 1e-3       vẽ train + val loss
```

---

## 11. Bài tập

1. **Tính tay:** mô hình 4 lớp cho xác suất [0,1; 0,6; 0,2; 0,1], nhãn thật là lớp thứ 3. Tính Categorical Cross-Entropy và gradient ∂L/∂z.
2. **Tính tay** 3 bước Momentum (β = 0,9, η = 0,1) cho một tham số w bắt đầu từ 1, với gradient lần lượt là 2, 2, −1.
3. **Tính tay** bước đầu tiên của Adam (η = 0,01) cho hai tham số có gradient lần lượt là 1000 và 0,001. Mỗi tham số thay đổi bao nhiêu? So sánh với SGD η = 0,01.
4. Trong thí nghiệm thung lũng hẹp (mục 3.6), đổi hệ số 50 thành 200 (thung lũng hẹp hơn nữa). Chạy lại. Khoảng lr chạy được của SGD thay đổi thế nào? Adam thì sao?
5. **Thử thách:** thêm **step decay** vào hàm `huan_luyen`: cứ 100 epoch thì nhân `optimizer.lr` với 0,5. Huấn luyện SGD lr = 3 trên hai mặt trăng 300 epoch, so sánh loss cao nhất và loss cuối với khi không có decay.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. L = −log(0,2) ≈ **1,609**. Nhãn one-hot = [0, 0, 1, 0]. ∂L/∂z = p − y = **[0,1; 0,6; −0,8; 0,1]**. Logit của lớp đúng bị đẩy lên mạnh, logit lớp 2 (đang bị cho 60%) bị đẩy xuống mạnh nhất.
2. - Bước 1: v = 0,9×0 + 2 = **2** → w = 1 − 0,1×2 = **0,8**
   - Bước 2: v = 0,9×2 + 2 = **3,8** → w = 0,8 − 0,38 = **0,42**
   - Bước 3: v = 0,9×3,8 + (−1) = **2,42** → w = 0,42 − 0,242 = **0,178**
   Dù gradient bước 3 đã đổi dấu (−1), w **vẫn tiếp tục giảm** nhờ quán tính. Đây là "quả bóng lăn quá đà": có ích khi gradient bị nhiễu, nhưng có thể vượt qua điểm thấp nhất.
3. Theo mục 3.5, bước đầu tiên của Adam = η × dấu(g). Cả hai tham số đều thay đổi **0,01** (giảm 0,01). Với SGD: tham số 1 thay đổi 0,01 × 1000 = **10** (khổng lồ), tham số 2 thay đổi 0,01 × 0,001 = **0,00001** (gần như đứng yên). Adam "san bằng" độ lớn gradient giữa các tham số.
4. Kết quả mẫu với hệ số 200:
   ```text
   SGD {0.005: 'chưa tới', 0.009: 'chưa tới', 0.01: 'chưa tới', 0.02: 'nổ', 0.039: 'nổ', 0.05: 'nổ'}
   Momentum {0.002: 217, 0.01: 99, 0.04: 'nổ', 0.1: 'nổ'}
   Adam {0.05: 'chưa tới', 0.2: 85, 0.5: 103, 2.0: 103}
   ```
   SGD chỉ ổn định khi lr < 2/200 = **0,01**. Nhưng ở lr nhỏ như vậy, hướng thoải w₁ đi cực chậm, nên **không lr nào** tới đích trong 500 bước. Momentum vẫn chạy được nhưng khoảng lr hẹp lại. Adam gần như không đổi (85–103 bước với lr 0,2–2), vì nó chuẩn hóa độ lớn gradient của từng tham số. **Thung lũng càng hẹp, Adam càng có lợi.**
5. Code:
```python
def huan_luyen_decay(X, y, kich_thuoc, optimizer, n_epochs, moi=100, gamma=0.5, seed=42):
    params = khoi_tao(kich_thuoc, seed); ls = []
    for epoch in range(n_epochs):
        if epoch > 0 and epoch % moi == 0:
            optimizer.lr *= gamma                     # step decay
        P, cache = forward(X, params); ls.append(log_loss(P.ravel(), y))
        optimizer.step(params, backward(y, params, cache))
    return params, ls

for ten, f in [("không decay", huan_luyen), ("step decay", huan_luyen_decay)]:
    params, ls = f(Xtr, ytr, [2, 16, 16, 1], SGD(3), 300)
    print(ten, round(max(ls), 2), round(ls[-1], 3), [round(ls[i], 3) for i in [100, 150, 200, 250, 299]])
```
   (Nhớ tạo lại `Xtr, ytr` từ `make_moons(n_samples=500, noise=0.2, random_state=42)` nếu đã bị ghi đè ở mục 6.2.)

   **Kết quả mẫu:**
   ```text
   không decay 3.08 0.049 [0.31, 0.057, 0.077, 0.058, 0.049]
   step decay 3.08 0.049 [0.31, 0.066, 0.06, 0.05, 0.049]
   ```
   Loss cao nhất **không đổi** (3,08), vì cú vọt xảy ra trong 100 epoch đầu, trước lần decay đầu tiên. Loss cuối cũng bằng nhau. Khác biệt nằm ở **đường đi**: không decay thì loss còn nhảy lên (0,057 → 0,077) ở giữa chừng; có decay thì loss giảm **đều** 0,066 → 0,06 → 0,05. Muốn tránh cú vọt ban đầu thì phải bắt đầu bằng lr nhỏ hơn hoặc dùng **warmup**.

---

## 12. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Loss cho hồi quy / nhị phân / nhiều lớp? | MSE (hoặc MAE, Huber) / Binary Cross-Entropy / Categorical Cross-Entropy. |
| Vì sao phân loại không dùng MSE? | Với sigmoid, gradient bị nhân p(1−p) ≈ 0 khi tự tin sai, nên gần như không học. |
| Gradient lớp ra của softmax + cross-entropy? | p − y_onehot. |
| Công thức Momentum? | v ← β·v + g; w ← w − η·v (β thường 0,9). |
| Adam kết hợp hai ý tưởng nào? | Momentum (trung bình gradient) + RMSProp (chia cho căn trung bình bình phương gradient). |
| Bước đầu tiên của Adam dài bao nhiêu? | Đúng bằng η, theo dấu của gradient, bất kể gradient lớn hay nhỏ. |
| lr mặc định của Adam trong PyTorch? | 0,001. |
| Loss có răng cưa, vọt lên nan: nguyên nhân hay gặp nhất? | Learning rate quá lớn. |
| Train loss giảm, val loss tăng là gì? | Overfitting. |
| LR schedule để làm gì? | Bước dài lúc đầu để đi nhanh, bước ngắn về sau để tinh chỉnh (step decay, cosine, warmup). |

**Bài tiếp theo:** 3.6 – Batch, Mini-batch, Epoch: học từng phần dữ liệu thay vì cả khối.
