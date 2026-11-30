# Bài 3.7 – Dropout, Batch Normalization, Early Stopping

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *Tìm lỗi trong code*

## 🎯 Sau bài này bạn sẽ

- Dùng 3 công cụ chống overfitting cho mạng nơ-ron: **weight decay (L2)**, **Dropout**, **Early Stopping**, và tự cài chúng vào `mini_nn`.
- Hiểu **Batch Normalization** làm gì, tính tay được với số cụ thể.
- Hiểu vì sao phải phân biệt **chế độ train** và **chế độ đánh giá** (chuẩn bị cho `model.train()` / `model.eval()` ở bài 3.9).
- Biết vì sao **không được khởi tạo trọng số bằng 0**, và cách khởi tạo **Xavier / He**.
- Dùng bảng chẩn đoán: **triệu chứng → nguyên nhân → cách sửa**.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 5 (tìm lỗi, nhắc lại overfitting, weight decay, Dropout, Early Stopping).
- **Buổi 2:** Mục 6 → 13 (so sánh, Batch Normalization, khởi tạo trọng số, bảng chẩn đoán, bài tập).

---

## 1. Tìm lỗi trong code 🐞

Một bạn đồng nghiệp gửi đoạn code huấn luyện mạng phân loại 150 khách hàng, kèm lời than: *"Train accuracy 100% mà test chỉ 80%. Mình đã thử mấy cấu hình, giữ lại cái có test cao nhất rồi."*

```python
params = khoi_tao([2, 512, 512, 1])                   # (1)
opt = Adam(0.01)
for epoch in range(5000):                              # (2)
    P, cache = forward(Xtr, params)
    opt.step(params, backward(ytr, params, cache))

acc_test = ((forward(Xte, params)[0].ravel() >= 0.5) == yte).mean()
print("Test:", acc_test)                               # (3) chạy lại nhiều lần với các cấu hình khác nhau,
                                                       #     giữ cấu hình có acc_test cao nhất
```

**Tìm 3 vấn đề** khiến mô hình overfit và kết quả đánh giá không đáng tin. Suy nghĩ 3 phút trước khi đọc đáp án.

Lời giải ở cuối bài.

Mục 6 áp dụng cả ba cách sửa. Ta kiểm soát độ phức tạp, theo dõi validation và chỉ mở test sau khi đã chốt mô hình.

---

## 2. Nhắc lại: overfitting trong mạng nơ-ron

Bài 2.6: overfitting là mô hình **học thuộc** train thay vì học **quy luật chung**. Mạng nơ-ron đặc biệt dễ overfit vì có **rất nhiều tham số**.

Từ đây đến mục 6, ta dùng **cùng một thí nghiệm** của bài 3.5 (mục 6.2) làm "bệnh nhân":

| | Giá trị |
|---|---|
| Dữ liệu | `make_moons(n_samples=300, noise=0.35, random_state=0)`, chia 150 train / 150 validation |
| Test | 1.000 mẫu mới: `make_moons(n_samples=1000, noise=0.35, random_state=1)` |
| Mạng | [2, 64, 64, 1], Adam lr = 0,01, batch toàn bộ, 2001 epoch |
| Triệu chứng | Train loss 0,005; val loss tốt nhất 0,228 ở epoch 30, đến cuối tăng lên **1,518** |

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| Regularization | Điều chuẩn | Mọi kỹ thuật giúp mô hình bớt học thuộc, tổng quát hóa tốt hơn | L2, Dropout, Early Stopping |
| Weight decay | Suy giảm trọng số | Tên gọi của L2 regularization trong Deep Learning | Mỗi bước kéo trọng số về gần 0 một chút |
| Dropout | Bỏ ngẫu nhiên | Khi huấn luyện, tắt ngẫu nhiên một phần nơ-ron ở mỗi bước | Tắt 50% nơ-ron lớp ẩn |
| Early Stopping | Dừng sớm | Dừng huấn luyện khi val loss không cải thiện nữa, giữ trọng số tốt nhất | Dừng ở epoch 80, giữ trọng số epoch 30 |
| Patience | Độ kiên nhẫn | Số epoch chờ thêm khi val không cải thiện trước khi dừng | patience = 50 |
| Batch Normalization | Chuẩn hóa theo lô | Chuẩn hóa đầu ra của một lớp theo thống kê của mini-batch | Đưa z về trung bình 0, độ lệch chuẩn 1 |

---

## 3. Weight decay (L2)

### 3.1. Ý tưởng

Giống Ridge ở bài 2.6: cộng thêm vào loss một khoản phạt **trọng số lớn**.

```text
  Loss mới = Loss cũ + (λ/2) · Σ w²
  Gradient mới của W = gradient cũ + λ · W
```

| Ký hiệu | Ý nghĩa |
|---|---|
| λ (lam-đa) | Độ mạnh của phạt, thường 1e-4 đến 1e-2 |
| Σ w² | Tổng bình phương mọi trọng số (thường **không** phạt bias) |

**Đọc bằng lời:** mỗi bước cập nhật, ngoài việc đi xuống dốc, trọng số còn bị **kéo về 0** một chút (tỉ lệ với chính nó). Trọng số lớn bị kéo mạnh. Mạng buộc phải dùng nhiều trọng số nhỏ thay vì vài trọng số khổng lồ, nên ranh giới quyết định **mượt hơn**, ít uốn lượn theo nhiễu.

### 3.2. Code

Chỉ cần sửa một dòng trong `backward`:

```python
grads[f"W{i}"] = cache[f"A{i-1}"].T @ dZ + weight_decay * params[f"W{i}"]   # thêm λ·W
```

> **AdamW:** với SGD, "cộng λ·W vào gradient" và "trừ thẳng λ·W khỏi trọng số" là như nhau. Với Adam thì **không**, vì Adam chia gradient cho √ŝ. Phiên bản **AdamW** trừ weight decay trực tiếp khỏi trọng số, cho kết quả tốt hơn và là chuẩn hiện nay (`torch.optim.AdamW`, bài 3.9). Ở đây ta giữ cách đơn giản để dễ hiểu.

---

## 4. Dropout

### 4.1. Ví von: đội bóng tập luyện

Một đội bóng có ngôi sao ghi mọi bàn thắng. Cả đội quen chuyền hết cho anh ấy. Hôm ngôi sao chấn thương, đội thua tan nát.

Huấn luyện viên đổi cách tập: **mỗi buổi tập, ngẫu nhiên cho vài người nghỉ**. Không ai biết hôm nay ai vắng, nên **ai cũng phải biết ghi bàn**, biết phối hợp với nhiều đồng đội khác nhau. Đến ngày **thi đấu thật**, cả đội ra sân đầy đủ, và đội mạnh hơn hẳn.

Dropout làm đúng như vậy với nơ-ron:
- **Lúc huấn luyện:** mỗi step, tắt ngẫu nhiên tỉ lệ p nơ-ron (đặt đầu ra bằng 0). Không nơ-ron nào được "ỷ lại" vào một nơ-ron khác.
- **Lúc dự đoán:** dùng **tất cả** nơ-ron.

### 4.2. Inverted dropout: vì sao phải chia cho (1 − p)?

Nếu lúc huấn luyện chỉ còn 50% nơ-ron hoạt động, tổng tín hiệu vào lớp sau chỉ bằng khoảng **một nửa** bình thường. Lúc dự đoán bật đủ 100%, tín hiệu đột nhiên **gấp đôi**, mạng bị "sốc". Cách sửa: lúc huấn luyện, **nhân** các nơ-ron còn sống với 1/(1 − p) để bù.

**Tính thử:** một lớp có 4 nơ-ron, đầu ra a = [2; 4; 6; 8], p = 0,5, mặt nạ ngẫu nhiên giữ nơ-ron 1 và 3:

| | Nơ-ron 1 | Nơ-ron 2 | Nơ-ron 3 | Nơ-ron 4 | Tổng |
|---|---|---|---|---|---|
| a gốc | 2 | 4 | 6 | 8 | 20 |
| Mặt nạ (1 = giữ) | 1 | 0 | 1 | 0 | |
| a × mặt nạ / (1 − 0,5) | **4** | 0 | **12** | 0 | **16** |

Tổng sau dropout là 16, gần với 20. Tính **trung bình** trên rất nhiều mặt nạ ngẫu nhiên, mỗi nơ-ron có kỳ vọng đúng bằng giá trị gốc: 0,5 × 0 + 0,5 × (a × 2) = a. Nhờ vậy lúc dự đoán **không cần làm gì thêm**.

### 4.3. Code: forward và backward có dropout

```python
def forward(X, params, p_drop=0.0, training=False, rng=None):
    so_lop = len(params) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        if i == so_lop:
            A = sigmoid(Z)                                       # lớp ra: không dropout
        else:
            A = relu(Z)
            if training and p_drop > 0:                          # CHỈ dropout khi huấn luyện
                M = (rng.random(A.shape) >= p_drop) / (1 - p_drop)   # mặt nạ đã nhân bù 1/(1-p)
                A = A * M
                cache[f"M{i}"] = M                               # lưu mặt nạ cho backward
        cache[f"Z{i}"], cache[f"A{i}"] = Z, A
    return A, cache

def backward(y, params, cache, weight_decay=0.0):
    so_lop = len(params) // 2
    n = len(y)
    grads = {}
    dZ = (cache[f"A{so_lop}"] - y.reshape(-1, 1)) / n
    for i in range(so_lop, 0, -1):
        grads[f"W{i}"] = cache[f"A{i-1}"].T @ dZ + weight_decay * params[f"W{i}"]
        grads[f"b{i}"] = dZ.sum(axis=0)
        if i > 1:
            dA = dZ @ params[f"W{i}"].T
            if f"M{i-1}" in cache:
                dA = dA * cache[f"M{i-1}"]       # nơ-ron bị tắt thì không nhận gradient
            dZ = dA * (cache[f"Z{i-1}"] > 0)
    return grads
```

**Đọc code:**
- Tham số `training` quyết định có dropout hay không. **Đây chính là lý do PyTorch có `model.train()` và `model.eval()`** (bài 3.9): cùng một mạng, hai chế độ hoạt động khác nhau.
- Backward nhân gradient với **cùng mặt nạ** đã dùng khi forward: nơ-ron bị tắt ở step này không đóng góp gì, nên cũng không được cập nhật.
- Mỗi step một mặt nạ mới: giống như mỗi step huấn luyện một **mạng con** khác nhau. Lúc dự đoán, dùng mạng đầy đủ giống như lấy **trung bình** của rất nhiều mạng con (ý tưởng ensemble, bài 2.10).

---

## 5. Early Stopping

### 5.1. Ý tưởng

Thí nghiệm "bệnh nhân": val loss thấp nhất ở epoch 30, sau đó tăng mãi. Cách chữa đơn giản nhất: **dừng lại** khi val loss không cải thiện nữa, và **quay về** trọng số tốt nhất.

```text
 loss │
      │╲                         ___────── val
      │ ╲                ___──‾‾
      │  ╲___  ___───‾‾‾
      │      ‾‾ ●  ← tốt nhất (epoch 30): LƯU trọng số
      │         ‾‾‾───___
      │                  ‾‾‾───────────── train
      └─────────┬─────────────┬─────────► epoch
               30            80
                    patience = 50 epoch không cải thiện → DỪNG, khôi phục trọng số epoch 30
```

Vì sao không dừng ngay khi val tăng lần đầu? Vì val loss **dao động** từ epoch này sang epoch khác. Tăng một lần chưa chắc đã là xu hướng. **Patience** cho phép chờ thêm vài epoch.

### 5.2. Code

```python
class EarlyStopping:
    def __init__(self, patience=50):
        self.patience = patience
        self.best = np.inf                  # val loss tốt nhất từ trước tới giờ
        self.best_epoch = 0
        self.best_params = None
        self.dem = 0                        # số epoch liên tiếp không cải thiện

    def __call__(self, val_loss, params, epoch):
        if val_loss < self.best:
            self.best, self.best_epoch, self.dem = val_loss, epoch, 0
            self.best_params = {k: v.copy() for k, v in params.items()}   # .copy(): chụp lại, không tham chiếu
        else:
            self.dem += 1
        return self.dem >= self.patience    # True = nên dừng
```

> ⚠️ Phải dùng `.copy()`. Nếu chỉ gán `self.best_params = params`, nó trỏ tới **cùng** các mảng đang bị optimizer sửa mỗi step, và cuối cùng bạn "khôi phục" về trọng số của epoch cuối. Đây là lỗi rất phổ biến. Trong PyTorch cũng phải `copy.deepcopy(model.state_dict())` hoặc lưu ra file (bài 3.9).

---

## 6. So sánh trên dữ liệu hai mặt trăng

### 6.1. Huấn luyện ứng viên và chọn bằng validation

Chạy các định nghĩa `sigmoid`, `relu`, `khoi_tao`, `log_loss` ở bài 3.4 và lớp `Adam` ở bài 3.5. Sau đó chạy `forward`, `backward` ở mục 4.3 và lớp `EarlyStopping` ở mục 5.2 của bài này. Dữ liệu mô phỏng lấy từ `make_moons` của scikit-learn. Các seed được đặt trong mã để đối chiếu lần chạy.

Ô đầu trả về trọng số đem đi so sánh, lịch sử loss và epoch của bộ trọng số đó. Với lịch cố định, dùng trọng số cuối. Với Early Stopping, dùng trọng số đã khôi phục. Epoch 0 là lúc chưa cập nhật lần nào.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=300, noise=0.35, random_state=0)
Xtr, Xval, ytr, yval = train_test_split(
    X, y, test_size=0.5, random_state=0
)

def huan_luyen(p_drop=0.0, weight_decay=0.0, patience=None,
               n_epochs=2000, seed=42):
    params = khoi_tao([2, 64, 64, 1], seed)
    opt = Adam(0.01)
    rng = np.random.default_rng(seed)
    dung_som = EarlyStopping(patience) if patience is not None else None
    ls_train, ls_val = [], []
    for epoch in range(n_epochs + 1):
        # Đo ở chế độ đánh giá. Epoch 0 đo trọng số khởi tạo.
        ls_train.append(log_loss(forward(Xtr, params)[0].ravel(), ytr))
        ls_val.append(log_loss(forward(Xval, params)[0].ravel(), yval))
        if dung_som and dung_som(ls_val[-1], params, epoch):
            break
        if epoch == n_epochs:
            break
        P, cache = forward(Xtr, params, p_drop, training=True, rng=rng)
        opt.step(params, backward(ytr, params, cache, weight_decay))
    if dung_som:
        return dung_som.best_params, ls_train, ls_val, dung_som.best_epoch
    return params, ls_train, ls_val, epoch
```

Chạy tiếp ô sau. Chấm từng ứng viên bằng validation loss của đúng bộ trọng số dự kiến bàn giao. Nếu hòa, giữ cấu hình xuất hiện trước trong danh sách.

```python
cau_hinh = {
    "Gốc": {},
    "L2 0.001": {"weight_decay": 1e-3},
    "L2 0.01": {"weight_decay": 1e-2},
    "Dropout 0.3": {"p_drop": 0.3},
    "Dropout 0.5": {"p_drop": 0.5},
    "Early Stopping (50)": {"patience": 50},
    "Dropout 0.5 + L2 0.01": {"p_drop": 0.5, "weight_decay": 1e-2},
}
ket_qua = {}
for ten, kw in cau_hinh.items():
    params, lt, lv, epoch_giu = huan_luyen(**kw)
    ket_qua[ten] = (lv[epoch_giu], params)
    print(f"{ten:<22} | dừng {len(lv) - 1:>4} | giữ {epoch_giu:>4} "
          f"| val loss {lv[epoch_giu]:.3f}")

ten_chon = min(ket_qua, key=lambda ten: ket_qua[ten][0])
_, params_chon = ket_qua[ten_chon]
print("Đã chốt:", ten_chon)
```

**Kết quả mẫu**

```text
Gốc                    | dừng 2000 | giữ 2000 | val loss 1.525
L2 0.001               | dừng 2000 | giữ 2000 | val loss 0.454
L2 0.01                | dừng 2000 | giữ 2000 | val loss 0.239
Dropout 0.3            | dừng 2000 | giữ 2000 | val loss 0.632
Dropout 0.5            | dừng 2000 | giữ 2000 | val loss 0.569
Early Stopping (50)    | dừng   80 | giữ   30 | val loss 0.228
Dropout 0.5 + L2 0.01  | dừng 2000 | giữ 2000 | val loss 0.239
Đã chốt: Early Stopping (50)
```

### 6.2. Báo cáo trên tập test giữ riêng

Chỉ chạy ô này sau khi đã chốt `params_chon`. Các mẫu test được sinh bằng seed riêng. Chấm mô hình đã chọn ở ngưỡng 0,5 cố định, như quy trình chọn checkpoint ở bài 3.13.

```python
Xte, yte = make_moons(n_samples=1000, noise=0.35, random_state=1)
p_test = forward(Xte, params_chon, training=False)[0].ravel()
print(f"Test accuracy: {((p_test >= 0.5) == yte).mean():.3f}")
```

```text
Test accuracy: 0.875
```

Với cách chia và cấu hình trong ví dụ, Early Stopping giữ epoch 30 và dừng sau 80 lần cập nhật. Lịch cố định của mạng gốc chạy tới 2.000 lần cập nhật và giữ trọng số có validation loss cao. L2 và Dropout thay đổi diễn biến loss, nên khi so sánh cần ghi rõ bộ trọng số nào được giữ. Thứ hạng có thể đổi với seed, dữ liệu hoặc cách đặt lịch huấn luyện. Nếu sigmoid của bài 3.4 báo tràn số khi tính hàm mũ ở các epoch muộn, có thể dùng `scipy.special.expit`, phiên bản sigmoid ổn định về số.

---

## 7. Batch Normalization

### 7.1. Vấn đề

Bài 1.11: chuẩn hóa dữ liệu **đầu vào** giúp Gradient Descent chạy tốt hơn nhiều. Nhưng trong mạng sâu, đầu vào của lớp 5 là đầu ra của lớp 4, và phân phối của nó **thay đổi liên tục** mỗi khi trọng số các lớp trước được cập nhật. Mỗi lớp phải học trên một "nền móng" đang xê dịch.

**Ý tưởng của Batch Normalization (BatchNorm):** chuẩn hóa ngay **bên trong** mạng, ở mỗi lớp, mỗi mini-batch.

### 7.2. Công thức

Với một nơ-ron, gọi z₁, z₂, ..., z_m là giá trị của nó trên m mẫu trong mini-batch:

```text
  μ  = trung bình của z trong batch
  σ² = phương sai của z trong batch
  ẑ  = (z − μ) / √(σ² + ε)            chuẩn hóa: trung bình 0, phương sai 1
  y  = γ · ẑ + β                       co giãn và dịch lại
```

| Ký hiệu | Ý nghĩa |
|---|---|
| μ, σ² | Thống kê tính trên **mini-batch hiện tại**, cho từng nơ-ron riêng |
| ε | Số rất nhỏ (ví dụ 1e-5), tránh chia cho 0 |
| γ (gam-ma), β | Hai tham số **học được**: mạng tự quyết định muốn phân phối rộng/hẹp, lệch bao nhiêu |

**Vì sao cần γ và β?** Nếu ép mọi lớp về trung bình 0, phương sai 1 thì có thể làm mất thông tin hữu ích. γ và β cho mạng quyền "hoàn tác" phần chuẩn hóa nếu cần. Ví dụ học được γ = σ và β = μ thì y = z như cũ.

### 7.3. Tính tay

Một nơ-ron, batch 4 mẫu: z = [2; 4; 6; 8]. Giả sử γ = 2, β = 1.

```text
  μ  = (2 + 4 + 6 + 8) / 4 = 5
  σ² = ((−3)² + (−1)² + 1² + 3²) / 4 = (9 + 1 + 1 + 9) / 4 = 5
  √σ² = √5 ≈ 2,236
  ẑ  = [−3; −1; 1; 3] / 2,236 = [−1,342; −0,447; 0,447; 1,342]
  y  = 2 · ẑ + 1 = [−1,683; 0,106; 1,894; 3,683]
```

```python
z = np.array([2., 4, 6, 8])
z_hat = (z - z.mean()) / np.sqrt(z.var() + 1e-5)
print(z.mean(), z.var(), z_hat.round(3), (2 * z_hat + 1).round(3))
```

**Kết quả mẫu:**

```text
5.0 5.0 [-1.342 -0.447  0.447  1.342] [-1.683  0.106  1.894  3.683]
```

### 7.4. Train khác eval

Lúc **dự đoán**, có khi chỉ có **1 mẫu**: không tính được trung bình và phương sai "của batch". Vì vậy:
- **Lúc huấn luyện:** dùng μ, σ² của mini-batch hiện tại, đồng thời cập nhật một **trung bình trượt** (running mean, running var) qua các batch.
- **Lúc dự đoán:** dùng running mean, running var đã lưu, **cố định**. Kết quả của một mẫu không phụ thuộc vào các mẫu khác đi cùng.

Đây là lý do thứ hai (sau Dropout) bắt buộc phải gọi `model.eval()` trước khi đánh giá trong PyTorch. Quên gọi thì kết quả dự đoán thay đổi theo batch, và rất khó phát hiện.

### 7.5. Lợi ích và cách dùng

| Lợi ích | Giải thích |
|---|---|
| Học nhanh hơn | Dùng được lr lớn hơn mà không nổ |
| Ít nhạy với khởi tạo | Mỗi lớp được chuẩn hóa lại, sai lệch không tích lũy |
| Một chút regularization | Thống kê batch hơi "ồn", có tác dụng giống thêm nhiễu |

- **Vị trí** hay dùng: `Linear → BatchNorm → ReLU` (PyTorch: `nn.BatchNorm1d` cho dữ liệu bảng, `nn.BatchNorm2d` cho ảnh, bài 3.10).
- **Không** tự cài backward của BatchNorm trong `mini_nn` (khá phức tạp). Từ bài 3.8, PyTorch tính hộ.
- Batch size **quá nhỏ** (2–4) làm thống kê batch rất ồn, BatchNorm hoạt động kém. Transformer dùng biến thể **LayerNorm** (chuẩn hóa theo từng mẫu thay vì theo batch, bài 3.12).

---

## 8. Khởi tạo trọng số

### 8.1. Vì sao không khởi tạo bằng 0 (hay bằng nhau)?

Thí nghiệm: mạng [2, 4, 1] trên hai mặt trăng, mọi trọng số khởi tạo **bằng nhau** (0,5).

```python
X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
params = khoi_tao([2, 4, 1])
for k in params:
    params[k][:] = 0.5 if k.startswith("W") else 0.0      # mọi trọng số = 0,5; bias = 0
opt = Adam(0.01)
for epoch in range(500):
    P, cache = forward(X, params)
    opt.step(params, backward(y, params, cache))
print(params["W1"].round(3))
print("Accuracy:", ((forward(X, params)[0].ravel() >= 0.5) == y).mean())
```

**Kết quả mẫu:**

```text
[[ 0.261  0.261  0.261  0.261]
 [-0.975 -0.975 -0.975 -0.975]]
Accuracy: 0.86
```

Sau 500 epoch, **4 cột của W1 vẫn giống hệt nhau**: 4 nơ-ron ẩn tính cùng một thứ, nhận cùng gradient, cập nhật giống nhau. Mạng 4 nơ-ron thực chất chỉ là **1 nơ-ron**, chỉ đạt 86% (bằng một đường thẳng). Khởi tạo ngẫu nhiên (`khoi_tao` mặc định) cho 98,2% với cùng mạng. Hiện tượng này gọi là **đối xứng** (symmetry): phải có ngẫu nhiên để **phá đối xứng**.

### 8.2. Ngẫu nhiên, nhưng lớn bao nhiêu?

Đưa dữ liệu qua 10 lớp ReLU, mỗi lớp 256 nơ-ron. Đo độ lệch chuẩn đầu ra từng lớp:

```python
rng = np.random.default_rng(0)
X_demo = rng.normal(size=(1000, 256))
for ten, do_lech in [("N(0, 1)", 1.0), ("N(0, 0.01)", 0.01), ("He", np.sqrt(2 / 256))]:
    A, ket_qua = X_demo, []
    for lop in range(10):
        W = rng.normal(0, do_lech, (256, 256))
        A = np.maximum(0, A @ W)                          # một lớp ReLU
        ket_qua.append(A.std())
    print(f"{ten:<11}", [f"{v:.0e}" for v in ket_qua])
```

**Kết quả mẫu:**

```text
N(0, 1)     ['9e+00', '1e+02', '1e+03', '1e+04', '2e+05', '2e+06', '2e+07', '2e+08', '3e+09', '3e+10']
N(0, 0.01)  ['9e-02', '1e-02', '1e-03', '1e-04', '2e-05', '2e-06', '2e-07', '2e-08', '2e-09', '3e-10']
He          ['8e-01', '8e-01', '8e-01', '9e-01', '1e+00', '1e+00', '9e-01', '9e-01', '1e+00', '1e+00']
```

**Đọc kết quả:**
- **Quá lớn** (độ lệch 1): tín hiệu **nổ** gấp khoảng 10 lần mỗi lớp, đến lớp 10 lên tới 3 × 10¹⁰. Gradient cũng nổ.
- **Quá nhỏ** (0,01): tín hiệu **tắt dần**, lớp 10 chỉ còn 3 × 10⁻¹⁰. Gradient biến mất.
- **He:** tín hiệu giữ ổn định quanh 1 qua cả 10 lớp. Đây là điều kiện để mạng sâu học được.

### 8.3. Hai công thức chuẩn

| Tên | Độ lệch chuẩn của W | Dùng với |
|---|---|---|
| **Xavier (Glorot)** | √(1 / n_vào) (một biến thể dùng √(2 / (n_vào + n_ra))) | Sigmoid, Tanh |
| **He (Kaiming)** | √(2 / n_vào) | **ReLU** |

(n_vào: số nơ-ron lớp trước.) Ý tưởng: mỗi nơ-ron cộng n_vào số hạng, nên chia độ lệch chuẩn cho √n_vào để tổng không phình to. ReLU giết một nửa tín hiệu (phần âm), nên He nhân thêm √2 để bù.

**Tính thử:** lớp 784 → 128 dùng ReLU: độ lệch He = √(2/784) ≈ **0,0505**.

> PyTorch đã khởi tạo hợp lý sẵn cho `nn.Linear` (bài 3.9), nên bạn hiếm khi phải tự làm. Nhưng khi mạng sâu "không học" (loss đứng yên từ đầu), khởi tạo là một trong những thứ đầu tiên nên nghi ngờ. `khoi_tao` của `mini_nn` dùng độ lệch cố định 0,5, đủ tốt cho mạng nông của các bài trước, nhưng không nên dùng cho mạng sâu.

---

## 9. Bảng chẩn đoán: triệu chứng → nguyên nhân → cách sửa

| Triệu chứng | Nguyên nhân hay gặp | Thử theo thứ tự |
|---|---|---|
| Train tốt, val tệ, val tăng dần | **Overfitting** | Early Stopping → L2/weight decay → Dropout → thêm dữ liệu / mạng nhỏ hơn |
| Train và val đều tệ, gần nhau | **Underfitting** | Mạng lớn hơn → huấn luyện lâu hơn → giảm regularization → tăng lr |
| Loss đứng yên từ đầu | lr quá nhỏ, khởi tạo sai, nơ-ron chết | Tăng lr → khởi tạo He → kiểm tra dữ liệu đầu vào |
| Loss răng cưa, vọt lên, ra `nan` | lr quá lớn, dữ liệu chưa chuẩn hóa | Giảm lr → chuẩn hóa → BatchNorm → gradient clipping |
| Mạng sâu học chậm hơn mạng nông | Vanishing gradient | ReLU → khởi tạo He → BatchNorm |
| Kết quả đánh giá thay đổi theo batch size | Quên chế độ eval (Dropout/BatchNorm vẫn bật) | `model.eval()` + `torch.no_grad()` khi đánh giá (bài 3.9) |

---

## 10. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Bật Dropout khi đánh giá | Chạy đánh giá 2 lần ra 2 kết quả khác nhau | Chế độ eval: `training=False` / `model.eval()` |
| Quên chia (1 − p) trong dropout | Lúc dự đoán, đầu ra lệch hẳn so với lúc train | Dùng inverted dropout |
| Dropout cả lớp ra | Dự đoán bị "nhiễu" mạnh | Thường chỉ dropout lớp ẩn |
| Early Stopping không khôi phục trọng số tốt nhất | Mô hình cuối là của epoch dừng, không phải epoch tốt nhất | Lưu bản sao (`.copy()`) và khôi phục |
| Dùng test để Early Stopping | Kết quả test lạc quan giả tạo | Early Stopping theo **validation** |
| Regularization quá mạnh | Train và val đều tệ (underfit) | Giảm λ hoặc p; chọn bằng validation |
| Khởi tạo bằng 0 | Mọi nơ-ron trong lớp có trọng số giống hệt nhau | Khởi tạo ngẫu nhiên (He cho ReLU) |

---

## 11. Ứng dụng trong thực tế

- **Y tế:** dữ liệu ảnh bệnh hiếm chỉ vài trăm mẫu. Early Stopping + Dropout + Data Augmentation (bài CV2.4) là bộ ba bắt buộc để mô hình không học thuộc ảnh của vài bệnh nhân.
- **Thị giác máy tính:** BatchNorm là thành phần chuẩn của hầu hết CNN hiện đại (ResNet, EfficientNet ở bài CV2.3). Nhờ nó mà mạng hơn 100 lớp mới huấn luyện được.
- **Mô hình ngôn ngữ:** Transformer dùng **Dropout** và **LayerNorm**, huấn luyện bằng **AdamW** (weight decay tách riêng). Đây là "công thức" chuẩn bạn sẽ gặp lại ở nhánh NLP.

---

## 12. Tóm tắt

1. Weight decay (L2): gradient += λ·W, kéo trọng số về 0. Với Adam nên dùng AdamW.
2. Dropout: khi train, tắt ngẫu nhiên p nơ-ron, nhân bù 1/(1 − p); khi dự đoán, dùng đủ.
3. Early Stopping: dừng khi val không cải thiện sau `patience` epoch, khôi phục trọng số tốt nhất.
4. BatchNorm: chuẩn hóa z theo mini-batch rồi co giãn γ, dịch β; khi dự đoán dùng running mean/var.
5. Dropout và BatchNorm hoạt động **khác nhau** giữa train và eval.
6. Không khởi tạo bằng nhau (đối xứng). ReLU → He: std = √(2/n_vào).
7. Luôn chẩn đoán bằng biểu đồ train/val loss rồi mới chọn công cụ sửa.

```text
                       Mạng học tốt, không học thuộc
                                    │
      ┌──────────────────┬──────────┴──────────┬────────────────────┐
  Chống overfitting   Ổn định quá trình học   Khởi tạo            Quy trình
  Early Stopping      BatchNorm               phá đối xứng        chọn bằng validation
  Weight decay (L2)   (train: thống kê batch; He cho ReLU         test chỉ 1 lần
  Dropout             eval: running mean)     Xavier cho tanh     train() vs eval()
```

### 🎉 Hoàn thành thư viện `mini_nn`

Bạn đã tự viết từ con số 0, chỉ bằng NumPy:

| Thành phần | Bài |
|---|---|
| `khoi_tao`, `forward` (có cache), `log_loss` | 3.3 |
| `backward`, `grad_check` | 3.4 |
| `SGD`, `Momentum`, `Adam` | 3.5 |
| `iterate_minibatches`, huấn luyện theo mini-batch | 3.6 |
| Dropout, weight decay, `EarlyStopping`, chế độ train/eval | 3.7 |

Từ bài 3.8, mỗi thành phần này sẽ có một "bản PyTorch" tương ứng. Trước khi sang PyTorch, hãy làm **buổi ôn tập** của lộ trình: tự viết lại `mini_nn` trong 90 phút mà không nhìn bài cũ.

---

## 13. Bài tập

1. **Tính tay:** một lớp có đầu ra a = [1; 3; 0; 5; 2], dropout p = 0,4, mặt nạ ngẫu nhiên giữ các nơ-ron 1, 2, 4. Tính đầu ra sau inverted dropout.
2. **Tính tay** BatchNorm cho batch z = [1; 1; 4; 10] với γ = 1, β = 0 (bỏ qua ε).
3. Tính độ lệch chuẩn khởi tạo He cho các lớp của mạng 784 – 256 – 128 – 10.
4. Trong thí nghiệm ở mục 6, thử thêm **Early Stopping + Dropout 0,3**, **Early Stopping + L2 1e-2**, và **L2 λ = 3e-2**. So sánh validation loss của trọng số được giữ với Early Stopping đơn thuần. Dùng train và validation cho toàn bộ bài tập.
5. **Thử thách:** sửa `khoi_tao` để có tham số `cach="he"` (dùng độ lệch √(2/n_vào)). Huấn luyện mạng **sâu** [2, 32, 32, 32, 32, 32, 32, 1] trên hai mặt trăng (500 mẫu, noise 0,2) bằng Adam lr = 0,01, 300 epoch, so sánh khởi tạo cũ (độ lệch 0,5) và He. In loss đầu, loss cuối trên train và accuracy trên validation.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

#### Tìm lỗi ở mục 1

1. Mạng 2 lớp ẩn, mỗi lớp 512 nơ-ron, có khoảng 265.000 tham số cho 150 mẫu. Mạng dễ học cả nhiễu. Mục 6 dùng 64 nơ-ron mỗi lớp ẩn.
2. Lịch 5.000 epoch thiếu theo dõi validation. Loss trên validation có thể tăng khi train loss vẫn giảm. Dùng Early Stopping để giữ trọng số ở epoch đã chọn.
3. Giữ cấu hình có test accuracy cao nhất đưa kết quả test vào bước chọn. So ứng viên trên validation, chốt cấu hình và báo cáo sau cùng trên tập test giữ riêng.

#### Bài tập mục 13

1. Hệ số bù 1/(1 − 0,4) = 1/0,6 ≈ 1,667. Đầu ra: [1 × 1,667; 3 × 1,667; 0; 5 × 1,667; 0] = **[1,667; 5; 0; 8,333; 0]**. (Nơ-ron 3 vốn đã bằng 0 nên được giữ hay không cũng như nhau.)
2. μ = (1 + 1 + 4 + 10) / 4 = **4**. σ² = (9 + 9 + 0 + 36) / 4 = **13,5**. √13,5 ≈ 3,674. ẑ = [−3; −3; 0; 6] / 3,674 = **[−0,816; −0,816; 0; 1,633]**. Trung bình 0, phương sai 1. ✓
3. Lớp 1: √(2/784) ≈ **0,0505**. Lớp 2: √(2/256) ≈ **0,0884**. Lớp 3: √(2/128) = **0,125**.
4. Truyền lần lượt `huan_luyen(patience=50, p_drop=0.3)`, `huan_luyen(patience=50, weight_decay=1e-2)` và `huan_luyen(weight_decay=3e-2)`. Với mỗi lần chạy, lấy `lv[epoch_giu]`. Trong lần chạy mẫu, Dropout dừng sớm giữ epoch 89 với loss 0,236. L2 dừng sớm giữ epoch 105 với loss 0,242. L2 mạnh dùng lịch cố định giữ epoch 2.000 với loss 0,356. Cả ba cao hơn 0,228 của Early Stopping đơn thuần.
5. Code:
```python
def khoi_tao(kich_thuoc, seed=42, cach="co_dinh"):
    rng = np.random.default_rng(seed); params = {}
    for i in range(1, len(kich_thuoc)):
        do_lech = np.sqrt(2 / kich_thuoc[i-1]) if cach == "he" else 0.5
        params[f"W{i}"] = rng.normal(0, do_lech, size=(kich_thuoc[i-1], kich_thuoc[i]))
        params[f"b{i}"] = np.zeros(kich_thuoc[i])
    return params

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=42)
for cach in ["co_dinh", "he"]:
    params = khoi_tao([2] + [32] * 6 + [1], cach=cach); opt = Adam(0.01)
    loss_dau = log_loss(forward(Xtr, params)[0].ravel(), ytr)
    for epoch in range(300):
        P, cache = forward(Xtr, params)
        opt.step(params, backward(ytr, params, cache))
    loss_cuoi = log_loss(forward(Xtr, params)[0].ravel(), ytr)
    acc_val = ((forward(Xval, params)[0].ravel() >= 0.5) == yval).mean()
    print(cach, round(loss_dau, 4), round(loss_cuoi, 4), acc_val)
```

Kết quả mẫu gồm loss train ban đầu, loss train cuối và accuracy validation.

```text
co_dinh 4.105 0.0118 0.94
he 0.6419 0.0091 0.95
```

Độ lệch khởi tạo He ở các lớp ẩn có 32 đầu vào là 0,25. Hãy so loss ban đầu để xem tác động của khởi tạo và so accuracy validation sau 300 epoch để xem tác động còn lại sau huấn luyện.

---

## 14. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Weight decay làm gì với gradient? | Cộng thêm λ·W: mỗi bước kéo trọng số về 0 một chút. |
| AdamW khác Adam + L2 ở đâu? | AdamW trừ weight decay trực tiếp khỏi trọng số, không đưa qua phép chia √ŝ của Adam. |
| Dropout hoạt động thế nào lúc train và lúc dự đoán? | Train: tắt ngẫu nhiên p nơ-ron, nhân bù 1/(1−p). Dự đoán: dùng đủ, không làm gì thêm. |
| Vì sao Dropout chống overfitting? | Nơ-ron không ỷ lại vào nhau; giống trung bình rất nhiều mạng con. |
| Early Stopping cần gì và làm gì? | Cần tập validation; dừng khi val không cải thiện sau `patience` epoch, khôi phục trọng số tốt nhất. |
| Lỗi hay gặp khi lưu trọng số tốt nhất? | Gán tham chiếu thay vì `.copy()` (PyTorch: deepcopy state_dict hoặc lưu file). |
| Công thức BatchNorm? | ẑ = (z − μ_batch)/√(σ²_batch + ε), y = γ·ẑ + β. |
| BatchNorm lúc dự đoán dùng thống kê nào? | Running mean và running var đã tích lũy khi train. |
| Vì sao không khởi tạo trọng số bằng nhau? | Mọi nơ-ron trong lớp tính và học giống hệt nhau (đối xứng). |
| Khởi tạo He? | W ~ N(0, √(2/n_vào)), dùng cho ReLU. |

**Bài tiếp theo:** 3.8 – PyTorch: Tensor, Autograd, dùng GPU: viết lại `mini_nn` bằng thư viện Deep Learning thật.
