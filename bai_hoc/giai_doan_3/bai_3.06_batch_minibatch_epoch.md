# Bài 3.6 – Batch, Mini-batch, Epoch

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 1 buổi (2–3 giờ) · Hình thức mở đầu: *Bảng so sánh*

## 🎯 Sau bài này bạn sẽ

- Phân biệt **Batch GD**, **Stochastic GD** và **Mini-batch GD**: ưu, nhược điểm của từng cách.
- Dùng đúng các thuật ngữ **epoch**, **iteration (step)**, **batch size**, và tính được số step mỗi epoch.
- Viết hàm `iterate_minibatches()` có **xáo trộn**, và hiểu vì sao bắt buộc phải xáo trộn.
- Thêm huấn luyện theo mini-batch vào `mini_nn`, so sánh batch size 1, 32 và toàn bộ dữ liệu.
- Biết cách chọn batch size phù hợp với bộ nhớ GPU.

---

## 1. Bảng so sánh: Ba cách ôn thi

Bạn có một cuốn đề cương **400 câu hỏi** để ôn thi. Ba người bạn ôn theo ba cách:

| | 🐢 An | 🐇 Bình | 🦊 Chi |
|---|---|---|---|
| Cách ôn | Làm **hết 400 câu**, rồi mới dò đáp án, rút kinh nghiệm **một lần** | Làm **1 câu**, dò đáp án ngay, rút kinh nghiệm, làm câu tiếp | Làm **32 câu**, dò đáp án, rút kinh nghiệm, làm 32 câu tiếp |
| Số lần rút kinh nghiệm sau một lượt đề cương | 1 | 400 | 13 |
| Mỗi lần rút kinh nghiệm | Rất chắc chắn (dựa trên 400 câu) | Dễ "lệch" theo một câu lạ | Khá chắc chắn (dựa trên 32 câu) |
| Tốc độ tiến bộ | Chậm: phải làm rất nhiều mới chỉnh được một lần | Nhanh nhưng **chao đảo** | Nhanh và **ổn định** |

Hầu hết mọi người chọn cách của **Chi**. Mạng nơ-ron cũng vậy: gần như mọi mô hình Deep Learning ngày nay đều học theo **mini-batch**.

Trong ví von này:
- Mỗi câu hỏi = một **mẫu dữ liệu**.
- "Rút kinh nghiệm" = một lần **cập nhật trọng số** (một step).
- Một lượt hết đề cương = một **epoch**.

---

## 2. Ba kiểu Gradient Descent

### 2.1. Khái niệm

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Batch Gradient Descent | GD toàn bộ | Mỗi lần cập nhật dùng **toàn bộ** dữ liệu train | Cách của An; cách `mini_nn` làm ở bài 3.4–3.5 |
| Stochastic Gradient Descent (SGD) | GD ngẫu nhiên | Mỗi lần cập nhật dùng **1 mẫu** ngẫu nhiên | Cách của Bình |
| Mini-batch Gradient Descent | GD theo lô nhỏ | Mỗi lần cập nhật dùng **một nhóm nhỏ** mẫu (vài chục đến vài trăm) | Cách của Chi |
| Batch size | Kích thước lô | Số mẫu trong một mini-batch | 32 |
| Iteration / Step | Bước | Một lần cập nhật trọng số (forward + backward + optimizer.step) | 1 lần rút kinh nghiệm |
| Epoch | Lượt | Một lần duyệt hết **toàn bộ** dữ liệu train | 1 lượt hết đề cương |

> **Chú ý tên gọi:** trong thực tế, người ta hay gọi mini-batch GD là "SGD" luôn. `torch.optim.SGD` trong PyTorch thực ra chạy trên bất kỳ batch size nào bạn đưa vào. Còn chữ "batch" trong "batch size" thường có nghĩa là **mini-batch**.

### 2.2. Vì sao một phần dữ liệu lại đủ?

Gradient của loss trên toàn bộ dữ liệu là **trung bình** gradient của từng mẫu. Lấy ngẫu nhiên 32 mẫu, gradient trung bình của 32 mẫu đó là một **ước lượng** khá tốt của gradient thật. Giống như thăm dò ý kiến 1.000 người là đủ đoán kết quả bầu cử của cả triệu người, nếu chọn người **ngẫu nhiên** (bài 1.10).

```text
  Gradient thật (400 mẫu)        ───────►               hướng chính xác
  Gradient 32 mẫu ngẫu nhiên     ──────╱►  hoặc ───╲──►  gần đúng, hơi lệch
  Gradient 1 mẫu                 ↗  ↘  ↑  ←             rất lệch, nhưng TRUNG BÌNH vẫn đúng hướng
```

### 2.3. So sánh

| | Batch GD | Stochastic GD (1 mẫu) | Mini-batch GD |
|---|---|---|---|
| Số step mỗi epoch | 1 | N | ⌈N / batch_size⌉ |
| Độ ồn của gradient | Không ồn | Rất ồn | Vừa phải |
| Tận dụng nhân ma trận / GPU | Có | **Không** (xử lý từng mẫu) | **Có** |
| Bộ nhớ cần | Toàn bộ dữ liệu | Rất ít | Vừa phải, chọn được |
| Dùng với dữ liệu lớn (1 triệu ảnh) | **Không vừa bộ nhớ** | Quá chậm | ✓ Mặc định |

---

## 3. Epoch, step, batch size: tính toán

### 3.1. Công thức

```text
  số step mỗi epoch = ⌈N / batch_size⌉
  tổng số step      = số step mỗi epoch × số epoch
```

| Ký hiệu | Ý nghĩa |
|---|---|
| N | Số mẫu trong tập train |
| ⌈ ⌉ | Làm tròn **lên** (batch cuối cùng có thể ít mẫu hơn) |

### 3.2. Tính thử: MNIST (Project 2)

MNIST có **N = 60.000** ảnh train.

| Batch size | Số step mỗi epoch | Batch cuối có bao nhiêu ảnh? |
|---|---|---|
| 32 | 60.000 / 32 = **1.875** | 32 (chia hết) |
| 64 | 60.000 / 64 = 937,5 → **938** | 60.000 − 937×64 = **32** |
| 128 | 468,75 → **469** | 96 |
| 256 | 234,375 → **235** | 96 |

Huấn luyện 10 epoch với batch size 64 = 938 × 10 = **9.380 step** (9.380 lần cập nhật trọng số).

```python
import math
for bs in [32, 64, 128, 256]:
    print(bs, math.ceil(60000 / bs))
```

**Kết quả mẫu:**

```text
32 1875
64 938
128 469
256 235
```

> **Hay bị hỏi khi phỏng vấn:** "Dữ liệu 10.000 mẫu, batch size 100, huấn luyện 5 epoch. Có bao nhiêu lần cập nhật trọng số?" Đáp án: 10.000 / 100 × 5 = **500**.

---

## 4. Code: chia mini-batch có xáo trộn

### 4.1. Hàm `iterate_minibatches`

```python
import numpy as np

def iterate_minibatches(X, y, batch_size, shuffle=True, rng=None):
    n = len(X)
    idx = np.arange(n)                          # chỉ số 0, 1, ..., n-1
    if shuffle:
        rng = rng or np.random.default_rng()
        rng.shuffle(idx)                        # xáo trộn CHỈ SỐ, X và y vẫn khớp nhau
    for bat_dau in range(0, n, batch_size):
        b = idx[bat_dau:bat_dau + batch_size]   # chỉ số của batch này
        yield X[b], y[b]                        # yield: trả về từng batch một

X_demo = np.arange(10).reshape(-1, 1) * 1.0
y_demo = np.arange(10)
for Xb, yb in iterate_minibatches(X_demo, y_demo, batch_size=4, rng=np.random.default_rng(0)):
    print(yb)
```

**Kết quả mẫu:**

```text
[4 6 2 7]
[3 5 9 0]
[8 1]
```

**Đọc kết quả:**
- 10 mẫu, batch size 4 → ⌈10/4⌉ = **3 batch**, batch cuối chỉ có 2 mẫu.
- Mỗi mẫu xuất hiện **đúng một lần** trong một epoch, theo thứ tự ngẫu nhiên.
- **`yield`** biến hàm thành **generator**: mỗi vòng `for` lấy ra một batch, không phải tạo sẵn tất cả batch trong bộ nhớ. `DataLoader` của PyTorch (bài 3.9) hoạt động theo đúng ý tưởng này.

> ⚠️ Xáo trộn **chỉ số** rồi dùng chung cho X và y. Nếu xáo X và y riêng biệt, nhãn sẽ không còn khớp với mẫu. Đây là lỗi im lặng: code vẫn chạy, nhưng mô hình học nhãn sai.

### 4.2. Thêm vào `mini_nn`

Dùng lại `khoi_tao`, `forward`, `log_loss`, `backward` (bài 3.4) và các optimizer `SGD`, `Momentum`, `Adam` (bài 3.5):

```python
def huan_luyen_mb(X, y, kich_thuoc, optimizer, n_epochs, batch_size, shuffle=True, seed=42):
    params = khoi_tao(kich_thuoc, seed)
    rng = np.random.default_rng(seed)
    loss_moi_epoch, loss_moi_step = [], []
    for epoch in range(n_epochs):
        for Xb, yb in iterate_minibatches(X, y, batch_size, shuffle, rng):   # vòng lặp TRONG: từng batch
            P, cache = forward(Xb, params)
            loss_moi_step.append(log_loss(P.ravel(), yb))
            optimizer.step(params, backward(yb, params, cache))              # 1 step = 1 lần cập nhật
        loss_moi_epoch.append(log_loss(forward(X, params)[0].ravel(), y))    # cuối epoch: loss trên toàn bộ train
    return params, loss_moi_epoch, loss_moi_step
```

**Cấu trúc hai vòng lặp** này sẽ theo bạn suốt quá trình làm Deep Learning:

```text
  for epoch in range(n_epochs):          ← vòng ngoài: lượt duyệt dữ liệu
      for batch in dữ_liệu:              ← vòng trong: từng mini-batch
          forward → loss → backward → optimizer.step
      đánh giá trên validation, in log, lưu mô hình...
```

Để ý: `backward` ở bài 3.4 chia gradient cho `n = len(y)`. Khi đưa vào một batch, `n` tự động là **batch size**, gradient là trung bình trên batch. Không cần sửa gì.

---

## 5. Thí nghiệm: batch size 1, 32 và toàn bộ

Cùng dữ liệu hai mặt trăng (400 mẫu train), cùng mạng [2, 16, 16, 1], cùng SGD lr = 0,1, cùng **20 epoch**:

```python
import time
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

for bs in [1, 32, 400]:
    t0 = time.perf_counter()
    params, ls_epoch, ls_step = huan_luyen_mb(Xtr, ytr, [2, 16, 16, 1], SGD(0.1), n_epochs=20, batch_size=bs)
    thoi_gian = time.perf_counter() - t0
    acc = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
    print(f"bs={bs:>3} | số step: {len(ls_step):>4} | loss epoch 1/5/20: {[round(ls_epoch[i], 3) for i in [0, 4, 19]]}"
          f" | acc test {acc:.2f} | {thoi_gian:.2f} giây")
```

**Kết quả mẫu** (thời gian phụ thuộc máy):

```text
bs=  1 | số step: 8000 | loss epoch 1/5/20: [0.321, 0.327, 0.063] | acc test 0.97 | 0.84 giây
bs= 32 | số step:  260 | loss epoch 1/5/20: [0.416, 0.28, 0.248] | acc test 0.86 | 0.02 giây
bs=400 | số step:   20 | loss epoch 1/5/20: [0.595, 0.525, 0.357] | acc test 0.86 | 0.00 giây
```

**Đọc kết quả:**
- **Cùng 20 epoch, số step khác hẳn nhau:** 8.000, 260 và 20. Batch size 1 cập nhật nhiều gấp 400 lần batch toàn bộ, nên **theo số epoch** nó học nhanh nhất (loss 0,063).
- **Nhưng nó chậm nhất theo thời gian** (0,84 giây so với 0,02 giây, gấp khoảng 40 lần). Xử lý 1 mẫu mỗi lần không tận dụng được phép nhân ma trận. Với mạng lớn trên GPU, chênh lệch còn lớn hơn rất nhiều.
- **Batch toàn bộ** chỉ cập nhật 20 lần trong 20 epoch: học rất chậm.
- **Mini-batch 32** là điểm cân bằng: mỗi epoch nhanh gần bằng batch toàn bộ, nhưng cập nhật nhiều gấp 13 lần.

### 5.1. So sánh công bằng: cùng số step

```python
params, ls_epoch, _ = huan_luyen_mb(Xtr, ytr, [2, 16, 16, 1], SGD(0.1), n_epochs=260, batch_size=400)
print("Batch toàn bộ, 260 step:", round(ls_epoch[-1], 3))
```

**Kết quả mẫu:**

```text
Batch toàn bộ, 260 step: 0.244
```

**Cùng 260 step**, batch toàn bộ đạt loss 0,244, gần bằng mini-batch 32 (0,248). Nhưng batch toàn bộ phải tính gradient trên **400 mẫu mỗi step**, còn mini-batch chỉ **32 mẫu**. Tức là mini-batch đạt kết quả **gần như nhau** với chỉ khoảng **1/12 khối lượng tính toán**. Đây là lý do mini-batch thắng.

### 5.2. Loss mỗi step "rung" nhưng vẫn đi xuống

```python
import matplotlib.pyplot as plt

_, ls_epoch, ls_step = huan_luyen_mb(Xtr, ytr, [2, 16, 16, 1], SGD(0.1), n_epochs=20, batch_size=32)
plt.plot(ls_step, alpha=0.4, label="loss từng step (1 batch)")
plt.plot(np.arange(1, 21) * 13 - 1, ls_epoch, "o-", label="loss toàn bộ train, cuối mỗi epoch")
plt.xlabel("Step"); plt.ylabel("Loss"); plt.legend(); plt.show()
```

**Bạn sẽ thấy:** đường loss từng step **răng cưa** dày đặc, vì mỗi batch là một nhóm 32 mẫu khác nhau, có batch dễ, có batch khó. Nhưng đường loss cuối mỗi epoch thì **giảm đều**. Đừng hoảng khi thấy loss từng step dao động: hãy nhìn **xu hướng**, hoặc vẽ trung bình trượt của nhiều step.

> **Ồn có hại không?** Không hẳn. Một chút "ồn" giúp mô hình **thoát** khỏi các hố nông trên mặt loss và thường **tổng quát hóa tốt hơn** batch quá lớn. Đây là một lý do mini-batch được ưa chuộng ngay cả khi dữ liệu vừa bộ nhớ.

---

## 6. Vì sao phải xáo trộn mỗi epoch?

### 6.1. Thí nghiệm: dữ liệu sắp xếp theo nhãn

Dữ liệu thật thường được lưu **có thứ tự**: file khách hàng xếp theo ngày, thư mục ảnh xếp theo loại ("cho/", rồi "meo/"). Giả lập bằng cách sắp xếp train theo nhãn: 207 mẫu lớp 0 trước, 193 mẫu lớp 1 sau.

```python
thu_tu = np.argsort(ytr, kind="stable")
X_sap, y_sap = Xtr[thu_tu], ytr[thu_tu]          # [0 0 0 ... 0 1 1 ... 1]

for xao_tron in [False, True]:
    params, ls_epoch, ls_step = huan_luyen_mb(X_sap, y_sap, [2, 16, 16, 1], SGD(0.1),
                                              n_epochs=20, batch_size=32, shuffle=xao_tron)
    ti_le_doan_1 = (forward(Xtr, params)[0].ravel() >= 0.5).mean()
    print(f"xáo trộn={xao_tron!s:<5} | loss epoch 1/5/10/20: {[round(ls_epoch[i], 3) for i in [0, 4, 9, 19]]}"
          f" | tỉ lệ đoán lớp 1: {ti_le_doan_1:.2f}")
    print("   loss 13 step của epoch cuối:", np.round(ls_step[-13:], 2))
```

**Kết quả mẫu:**

```text
xáo trộn=False | loss epoch 1/5/10/20: [0.596, 0.418, 0.374, 0.355] | tỉ lệ đoán lớp 1: 0.60
   loss 13 step của epoch cuối: [0.77 0.22 0.16 0.12 0.11 0.2  0.42 0.56 0.32 0.11 0.06 0.12 0.08]
xáo trộn=True  | loss epoch 1/5/10/20: [0.41, 0.282, 0.265, 0.248] | tỉ lệ đoán lớp 1: 0.50
   loss 13 step của epoch cuối: [0.25 0.27 0.19 0.1  0.31 0.47 0.4  0.18 0.2  0.29 0.12 0.17 0.3 ]
```

**Đọc kết quả:**
- **Không xáo trộn:** loss từng step có dạng **con lắc**. Step đầu epoch loss 0,77: mô hình vừa học xong toàn lớp 1 ở cuối epoch trước, giờ gặp toàn lớp 0 nên sai nặng. Rồi nó dần "quen" lớp 0 (0,22 → 0,11). Đến khi chuyển sang các batch lớp 1 (khoảng step thứ 7), loss lại vọt lên 0,42 → 0,56. Mô hình bị **kéo qua kéo lại**, luôn "nhớ" nhóm vừa học gần nhất.
- Hậu quả: loss train cuối cùng **cao hơn** (0,355 so với 0,248), và mô hình **lệch về lớp 1** (đoán lớp 1 cho 60% mẫu, trong khi thực tế chỉ có 48%), vì lớp 1 luôn là thứ nó học **sau cùng**.
- **Có xáo trộn:** mỗi batch chứa cả hai lớp, gradient mỗi step đều là ước lượng "công bằng" của gradient thật.

### 6.2. Quy tắc

1. **Luôn xáo trộn tập train** ở **mỗi** epoch (không chỉ một lần đầu). PyTorch: `DataLoader(..., shuffle=True)`.
2. **Không cần xáo trộn** validation và test: ở đó ta chỉ forward để đo, không cập nhật trọng số.
3. Ngoại lệ: dữ liệu **chuỗi thời gian**. Khi **chia** train/test thì không được xáo (bài 2.17: phải chia theo thời gian). Nhưng các **đoạn chuỗi** trong tập train vẫn có thể xáo thứ tự giữa các batch.

---

## 7. Chọn batch size

### 7.1. Batch size và bộ nhớ

Khi forward, mạng phải **giữ lại** các giá trị Z, A của mọi lớp cho **mọi mẫu trong batch** (cache, bài 3.3) để dùng khi backward. Bộ nhớ cho phần này **tỉ lệ thuận với batch size**.

```text
  Bộ nhớ GPU ≈ trọng số + gradient + trạng thái optimizer      (không đổi theo batch size)
             + giá trị trung gian (cache) × batch size            (tăng theo batch size)
```

Với ảnh lớn và mạng sâu (CNN, Transformer), phần cache chiếm phần lớn bộ nhớ. Gặp lỗi `CUDA out of memory` (bài 3.8) thì việc đầu tiên là **giảm batch size**.

### 7.2. Quy tắc thực hành

| Tình huống | Gợi ý |
|---|---|
| Bắt đầu | **32 hoặc 64** |
| Hết bộ nhớ GPU | Giảm một nửa: 64 → 32 → 16 |
| GPU còn nhiều bộ nhớ, muốn chạy nhanh hơn | Tăng lên 128, 256 |
| Tăng batch size | Thường phải **tăng lr** theo (batch gấp đôi thì thử lr gấp đôi) |
| Dữ liệu nhỏ (vài trăm mẫu) | Batch nhỏ (16–32) để có đủ số step |

- Người ta hay chọn **lũy thừa của 2** (32, 64, 128). Phần cứng GPU xử lý các kích thước này hiệu quả, dù không bắt buộc.
- Batch size **rất lớn** (hàng nghìn) tính rất nhanh nhưng gradient ít ồn, đôi khi tổng quát hóa **kém hơn** một chút nếu không chỉnh lr và schedule cẩn thận.

---

## 8. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Nhầm epoch với step | Đọc "huấn luyện 1.000 step" tưởng là 1.000 epoch | Step = 1 lần cập nhật; epoch = 1 lượt hết dữ liệu |
| Không xáo trộn train | Loss từng step dao động theo chu kỳ; mô hình lệch về nhóm cuối | Xáo trộn **mỗi** epoch |
| Xáo X và y riêng biệt | Mô hình không học được gì (accuracy ≈ đoán bừa) | Xáo **chỉ số**, dùng chung cho X và y |
| Hoảng khi loss từng step răng cưa | Định giảm lr dù loss theo epoch vẫn giảm đều | Nhìn xu hướng loss theo epoch hoặc trung bình trượt |
| Gradient tính tổng thay vì trung bình | Đổi batch size là phải chọn lại lr từ đầu | Chia cho số mẫu trong batch (bài 3.4) |
| Batch size 1 cho "học kỹ" | Huấn luyện cực chậm | Dùng 32–64; tận dụng nhân ma trận |

---

## 9. Ứng dụng trong thực tế

- **Huấn luyện mô hình ngôn ngữ lớn:** dữ liệu hàng nghìn tỷ từ, không thể đưa vào bộ nhớ cùng lúc. Mô hình chỉ đi qua dữ liệu khoảng **1 epoch** (mỗi đoạn văn thấy một lần), với hàng trăm nghìn step. Ở quy mô này người ta đếm **step** thay vì epoch.
- **Hệ thống gợi ý trực tuyến:** dữ liệu click của khách đến liên tục, mô hình được cập nhật theo từng mini-batch dữ liệu mới (online learning), không chờ gom đủ mới học.
- **Ảnh y tế độ phân giải cao:** mỗi ảnh rất lớn, GPU chỉ chứa được batch size 2–4. Kỹ sư dùng kỹ thuật **gradient accumulation**: cộng dồn gradient của nhiều batch nhỏ rồi mới cập nhật một lần, để mô phỏng một batch lớn.

---

## 10. Tóm tắt

1. Batch GD: cả dữ liệu mỗi step. SGD: 1 mẫu. Mini-batch: một nhóm nhỏ (mặc định).
2. Epoch = 1 lượt hết dữ liệu; step = 1 lần cập nhật; số step mỗi epoch = ⌈N / batch_size⌉.
3. Gradient trên mini-batch ngẫu nhiên là ước lượng tốt của gradient thật.
4. Cùng số step, mini-batch đạt kết quả gần bằng batch toàn bộ với khối lượng tính nhỏ hơn nhiều.
5. Loss từng step răng cưa là bình thường; nhìn xu hướng theo epoch.
6. Luôn xáo trộn train mỗi epoch, xáo chỉ số dùng chung cho X và y.
7. Batch size bắt đầu từ 32–64; hết bộ nhớ thì giảm; tăng batch thì thử tăng lr.

```text
                         Mini-batch
                             │
      ┌──────────────────────┼───────────────────────┐
   Thuật ngữ             Huấn luyện               Thực hành
   epoch: 1 lượt         2 vòng lặp:              xáo trộn mỗi epoch
   step: 1 lần cập nhật  epoch → batch            bs 32–64 để bắt đầu
   ⌈N/bs⌉ step/epoch     forward→backward→step    hết bộ nhớ → giảm bs
                         loss step răng cưa: ok   bs tăng → lr tăng
```

---

## 11. Bài tập

1. Dữ liệu 50.000 ảnh, batch size 128, huấn luyện 15 epoch. Tính số step mỗi epoch, số ảnh trong batch cuối, và tổng số step.
2. Một bài báo viết: "Huấn luyện 100.000 step với batch size 256 trên tập 1,28 triệu ảnh." Mô hình đã đi qua dữ liệu khoảng bao nhiêu epoch?
3. Chạy thí nghiệm ở mục 5 với `Adam(0.01)` thay cho `SGD(0.1)`, batch size 1, 32, 400, 20 epoch. So sánh loss cuối và thời gian.
4. **Tìm lỗi:** đoạn code sau chạy được nhưng mô hình chỉ đạt accuracy khoảng 50%. Vì sao?
```python
def iterate_minibatches_loi(X, y, batch_size):
    X = X[np.random.permutation(len(X))]
    y = y[np.random.permutation(len(y))]
    for i in range(0, len(X), batch_size):
        yield X[i:i+batch_size], y[i:i+batch_size]
```
5. **Thử thách:** viết hàm `huan_luyen_mb` có thêm **validation**: cuối mỗi epoch tính loss trên `X_val, y_val`. Dùng dữ liệu overfitting ở bài 3.5 (mục 6.2): `make_moons(n_samples=300, noise=0.35, random_state=0)`, mạng [2, 64, 64, 1], Adam lr = 0,01, batch size 16, 100 epoch. In epoch có val loss thấp nhất. So với huấn luyện batch toàn bộ ở bài 3.5 (val tốt nhất ở epoch 30), điểm overfitting đến sớm hơn hay muộn hơn tính theo **epoch**? Vì sao?

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. 50.000 / 128 = 390,625 → **391 step mỗi epoch**. Batch cuối: 50.000 − 390 × 128 = **80 ảnh**. Tổng: 391 × 15 = **5.865 step**.
2. Tổng số ảnh đã xử lý: 100.000 × 256 = 25,6 triệu. Số epoch ≈ 25,6 / 1,28 = **20 epoch**.
3. Code: chỉ thay `SGD(0.1)` bằng `Adam(0.01)` trong vòng lặp ở mục 5. Kết quả mẫu (loss epoch 1/5/10/15/20, acc test):
   ```text
   bs=  1 | [0.269, 0.071, 0.063, 0.066, 0.035] | acc 0.95 | 1.00 giây
   bs= 32 | [0.349, 0.245, 0.127, 0.075, 0.06]  | acc 0.98 | 0.04 giây
   bs=400 | [0.583, 0.478, 0.39, 0.336, 0.301]  | acc 0.85 | 0.01 giây
   ```
   - Với Adam, batch 32 tốt hơn hẳn SGD cùng batch (loss 0,06 so với 0,248; acc 0,98 so với 0,86).
   - Batch 1 có loss train thấp nhất nhưng **acc test thấp hơn** batch 32, và loss **không giảm đều** (0,063 → 0,066 → 0,035): mỗi step Adam đi một bước dài theo đúng 1 mẫu, quá ồn. Batch size càng nhỏ thì lr thường phải càng nhỏ.
   - Batch toàn bộ vẫn chậm nhất về số epoch: chỉ 20 lần cập nhật.
4. X và y được xáo trộn bằng **hai hoán vị khác nhau**. Sau khi xáo, mẫu X[i] không còn đi với nhãn y[i] của nó: nhãn bị gán ngẫu nhiên. Mô hình không thể học được gì, accuracy ≈ 50% (đoán bừa). Sửa: tạo **một** hoán vị `idx = np.random.permutation(len(X))` rồi dùng `X[idx]`, `y[idx]`.
5. Code:
```python
def huan_luyen_mb_val(X, y, X_val, y_val, kich_thuoc, optimizer, n_epochs, batch_size, seed=42):
    params = khoi_tao(kich_thuoc, seed); rng = np.random.default_rng(seed)
    ls_train, ls_val = [], []
    for epoch in range(n_epochs):
        for Xb, yb in iterate_minibatches(X, y, batch_size, True, rng):
            P, cache = forward(Xb, params)
            optimizer.step(params, backward(yb, params, cache))
        ls_train.append(log_loss(forward(X, params)[0].ravel(), y))
        ls_val.append(log_loss(forward(X_val, params)[0].ravel(), y_val))
    return params, ls_train, ls_val

X2, y2 = make_moons(n_samples=300, noise=0.35, random_state=0)
Xtr2, Xval2, ytr2, yval2 = train_test_split(X2, y2, test_size=0.5, random_state=0)
_, lt, lv = huan_luyen_mb_val(Xtr2, ytr2, Xval2, yval2, [2, 64, 64, 1], Adam(0.01), 100, 16)
print("Val loss thấp nhất ở epoch", int(np.argmin(lv)), round(min(lv), 3))
```
   Kết quả mẫu: val loss thấp nhất ở **epoch 6** (0,218), đến epoch 100 đã tăng lên 0,451. Với batch size 16, mỗi epoch có ⌈150/16⌉ = 10 step, nên điểm val thấp nhất đến **sớm hơn nhiều tính theo epoch** (epoch 6 so với epoch 30), vì sau mỗi epoch mô hình đã cập nhật 10 lần thay vì 1. Tính theo **số step** thì hai cách gần nhau hơn. Bài học: khi so sánh "dừng ở epoch nào", phải ghi rõ batch size.

---

## 12. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Epoch là gì? | Một lượt duyệt hết toàn bộ dữ liệu train. |
| Step (iteration) là gì? | Một lần cập nhật trọng số (forward + backward + optimizer.step). |
| Số step mỗi epoch? | ⌈N / batch_size⌉. |
| 60.000 mẫu, batch 64: bao nhiêu step mỗi epoch? | 938. |
| Batch GD, SGD, Mini-batch GD khác nhau ở đâu? | Số mẫu dùng cho mỗi lần cập nhật: toàn bộ / 1 / một nhóm nhỏ. |
| Vì sao mini-batch thắng batch toàn bộ? | Kết quả gần bằng theo số step nhưng mỗi step tính ít hơn nhiều; vừa bộ nhớ. |
| Vì sao mini-batch thắng SGD 1 mẫu? | Tận dụng nhân ma trận/GPU, gradient ít ồn hơn. |
| Vì sao phải xáo trộn mỗi epoch? | Tránh mô hình bị kéo theo thứ tự dữ liệu, mỗi batch là ước lượng công bằng. |
| Gặp `CUDA out of memory`, làm gì đầu tiên? | Giảm batch size. |
| Batch size khởi đầu hay dùng? | 32 hoặc 64. |

**Bài tiếp theo:** 3.7 – Dropout, Batch Normalization, Early Stopping: chống overfitting và giúp mạng học ổn định.
