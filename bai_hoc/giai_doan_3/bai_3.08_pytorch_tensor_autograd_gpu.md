# Bài 3.8 – PyTorch: Tensor, Autograd, dùng GPU

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *Thử thách có tính giờ*

## 🎯 Sau bài này bạn sẽ

- Làm việc với **tensor**: tạo, đổi shape, `dtype`, broadcasting, chuyển qua lại với NumPy.
- Chuyển tính toán sang **GPU** bằng `.to(device)` trên Google Colab.
- Hiểu **autograd**: `requires_grad`, `.backward()`, `.grad`, `zero_grad`, `torch.no_grad()`, `.detach()`, `.item()`.
- Kiểm chứng: autograd tính ra **đúng** bảng gradient bạn đã tính tay ở bài 3.4.
- Viết lại `mini_nn` bằng tensor + autograd, và tự sửa được 3 loại lỗi kinh điển: **shape**, **dtype**, **device**.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 4 (thử thách tốc độ, tensor, GPU).
- **Buổi 2:** Mục 5 → 11 (autograd, viết lại `mini_nn`, các lỗi kinh điển, bài tập).

> **Chuẩn bị:** mở Google Colab, vào `Runtime → Change runtime type → T4 GPU` (bài 0.2). PyTorch đã cài sẵn trên Colab. Ví dụ trong bài dùng PyTorch 2.x.

---

## 1. Thử thách có tính giờ ⏱️

**Đoán trước khi chạy (1 phút):** nhân hai ma trận 4000 × 4000. Cách nào nhanh nhất, nhanh hơn bao nhiêu lần?

- (A) NumPy trên CPU
- (B) PyTorch trên CPU
- (C) PyTorch trên GPU

```python
import time
import numpy as np
import torch

n = 4000
A = np.random.rand(n, n).astype(np.float32)
B = np.random.rand(n, n).astype(np.float32)

t0 = time.perf_counter(); A @ B; t_numpy = time.perf_counter() - t0

At, Bt = torch.from_numpy(A), torch.from_numpy(B)
At @ Bt                                                    # chạy "khởi động" 1 lần
t0 = time.perf_counter(); At @ Bt; t_cpu = time.perf_counter() - t0

print(f"NumPy CPU:   {t_numpy:.3f} giây")
print(f"PyTorch CPU: {t_cpu:.3f} giây")

if torch.cuda.is_available():
    Ag, Bg = At.to("cuda"), Bt.to("cuda")                  # chép dữ liệu sang GPU
    Ag @ Bg; torch.cuda.synchronize()                      # khởi động GPU
    t0 = time.perf_counter(); Ag @ Bg; torch.cuda.synchronize(); t_gpu = time.perf_counter() - t0
    print(f"PyTorch GPU: {t_gpu:.4f} giây  → nhanh gấp {t_cpu / t_gpu:.0f} lần CPU")
```

**Kết quả mẫu** (máy tính xách tay, chỉ có CPU):

```text
NumPy CPU:   0.404 giây
PyTorch CPU: 0.614 giây
```

**Đọc kết quả:**
- Trên **CPU**, NumPy và PyTorch **ngang nhau** (cùng dùng các thư viện nhân ma trận tối ưu bên dưới). Chênh lệch nhỏ giữa hai lần đo là bình thường.
- Trên **GPU** của Colab, bạn sẽ thấy PyTorch nhanh hơn CPU **từ vài lần đến vài chục lần** tùy loại GPU và CPU. Hãy tự chạy và ghi lại con số của bạn.
- **Đáp án:** (C). Nhưng lợi thế của PyTorch không chỉ là GPU. Nó còn **tự tính đạo hàm** (mục 5): thứ mà bạn đã phải viết tay suốt bài 3.4–3.7.

> **Vì sao phải `torch.cuda.synchronize()`?** GPU chạy **bất đồng bộ**: lệnh `Ag @ Bg` trả về ngay, GPU vẫn đang tính phía sau. Muốn đo thời gian đúng phải chờ GPU làm xong.

---

## 2. PyTorch là gì?

📌 **Thuật ngữ**

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích 1 câu | Ví dụ |
|---|---|---|---|
| PyTorch | PyTorch | Thư viện Deep Learning mã nguồn mở, phổ biến nhất trong nghiên cứu và ngày càng phổ biến trong sản phẩm | `import torch` |
| Tensor | Tensor | Mảng nhiều chiều giống `np.ndarray`, chạy được trên GPU và tự theo dõi đạo hàm | Ảnh màu: tensor (3, 224, 224) |
| Device | Thiết bị | Nơi tensor nằm và được tính toán: CPU hay GPU | `"cpu"`, `"cuda"` |
| CUDA | CUDA | Nền tảng của NVIDIA để chạy tính toán trên GPU | `torch.cuda.is_available()` |
| Autograd | Tự động tính đạo hàm | Cơ chế ghi lại phép tính khi forward để tự làm backprop | `loss.backward()` |
| Computational graph | Đồ thị tính toán | Sơ đồ các phép tính PyTorch tự dựng khi forward (bài 3.4) | x → z → p → L |

**PyTorch = NumPy chạy được trên GPU + tự động tính đạo hàm.** Hầu hết những gì bạn biết về NumPy (bài 1.3) dùng lại được gần như nguyên vẹn.

---

## 3. Tensor

### 3.1. Tạo tensor

```python
import torch

a = torch.tensor([[1., 2.], [3., 4.]])
print(a)
print(a.dtype, a.shape, a.ndim)

print(torch.zeros(2, 3))                  # toàn số 0
print(torch.ones(2))                      # toàn số 1
print(torch.arange(6).reshape(2, 3))      # 0..5, giống np.arange
print(torch.randn(2, 2).shape)            # số ngẫu nhiên phân phối chuẩn
```

**Kết quả mẫu:**

```text
tensor([[1., 2.],
        [3., 4.]])
torch.float32 torch.Size([2, 2]) 2
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([1., 1.])
tensor([[0, 1, 2],
        [3, 4, 5]])
torch.Size([2, 2])
```

| NumPy | PyTorch |
|---|---|
| `np.array(...)` | `torch.tensor(...)` |
| `a.shape` → `(2, 2)` | `a.shape` → `torch.Size([2, 2])` (dùng như tuple) |
| `np.zeros`, `np.ones`, `np.arange` | `torch.zeros`, `torch.ones`, `torch.arange` |
| `np.random.randn` | `torch.randn` |
| `a @ b`, `a.T`, `a.sum(axis=0)` | `a @ b`, `a.T`, `a.sum(dim=0)` (`axis=` cũng chạy được) |
| `np.maximum(0, z)` | `torch.relu(z)` |

### 3.2. dtype: điều khác biệt quan trọng nhất

```python
import numpy as np

n = np.array([1.5, 2.5])
print(n.dtype)                                    # NumPy mặc định float64
print(torch.from_numpy(n).dtype)                  # giữ nguyên float64
print(torch.tensor(n, dtype=torch.float32).dtype) # ép sang float32
print(torch.tensor([1, 2, 3]).dtype)              # số nguyên → int64
```

**Kết quả mẫu:**

```text
float64
torch.float64
torch.float32
torch.int64
```

**Quy tắc:** Deep Learning dùng **`float32`** cho dữ liệu và trọng số (nhanh hơn, tốn một nửa bộ nhớ so với float64, đủ chính xác). Nhãn phân loại nhiều lớp dùng **`int64`** (bài 3.9). Dữ liệu đến từ NumPy/Pandas thường là float64, nên **luôn ép sang float32** khi tạo tensor.

### 3.3. Đổi shape và broadcasting

```python
x = torch.arange(6.)
print(x.view(2, 3))               # view: đổi shape, dùng chung bộ nhớ
print(x.reshape(3, 2).T)          # reshape: giống NumPy; .T: chuyển vị

# Broadcasting y hệt NumPy: lớp ẩn của mạng 2–2–1 (bài 3.3)
X  = torch.tensor([[1.0, 0.5], [-0.5, 1.5]])
W1 = torch.tensor([[0.5, -0.3], [0.2, 0.8]])
b1 = torch.tensor([0.1, 0.1])
print(X @ W1 + b1)                # b1 được cộng vào mọi hàng
```

**Kết quả mẫu:**

```text
tensor([[0., 1., 2.],
        [3., 4., 5.]])
tensor([[0., 2., 4.],
        [1., 3., 5.]])
tensor([[0.7000, 0.2000],
        [0.1500, 1.4500]])
```

Khớp với Z1 của bài 3.3 (mục 4.2). ✓

### 3.4. Qua lại với NumPy

```python
n = np.array([1.5, 2.5])
t = torch.from_numpy(n)       # KHÔNG sao chép: dùng chung bộ nhớ với n
n[0] = 100
print(t)
```

**Kết quả mẫu:**

```text
tensor([100.0000,   2.5000], dtype=torch.float64)
```

Sửa `n` thì `t` cũng đổi theo. Muốn tách hẳn thì dùng `torch.tensor(n)` (sao chép).

| Chiều chuyển | Cách viết | Ghi chú |
|---|---|---|
| NumPy → tensor | `torch.tensor(n, dtype=torch.float32)` | Sao chép, an toàn |
| NumPy → tensor | `torch.from_numpy(n)` | Dùng chung bộ nhớ, nhanh |
| tensor → NumPy | `t.numpy()` | Chỉ khi t ở CPU và không cần gradient |
| tensor có gradient, ở GPU → NumPy | `t.detach().cpu().numpy()` | Công thức "an toàn" nên nhớ |
| tensor 1 phần tử → số Python | `t.item()` | Dùng khi in loss, ghi log |

---

## 4. GPU: `.to(device)`

### 4.1. Mẫu code chuẩn

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Đang dùng:", device)

x = torch.randn(3, 4)              # mặc định tạo trên CPU
x = x.to(device)                   # chép sang GPU (nếu có)
print(x.device)

y = torch.randn(3, 4, device=device)   # hoặc tạo thẳng trên thiết bị
z = x + y                          # hai tensor cùng thiết bị → tính được
print(z.device)
```

**Kết quả mẫu** (trên Colab có GPU):

```text
Đang dùng: cuda
cuda:0
cuda:0
```

Trên máy không có GPU, mọi thứ in ra `cpu` và code **vẫn chạy**. Đây là lý do luôn viết `device = "cuda" if ... else "cpu"`: một đoạn code chạy được ở mọi nơi.

### 4.2. Ba quy tắc về device

1. **Mọi tensor tham gia một phép tính phải cùng thiết bị.** Dữ liệu, trọng số, nhãn: tất cả phải `.to(device)`.
2. **Chép dữ liệu giữa CPU và GPU tốn thời gian.** Chép một lần rồi tính nhiều, đừng chép qua lại trong mỗi step.
3. **Muốn đưa kết quả về NumPy / in / vẽ:** `.cpu()` trước.

### 4.3. Khi nào GPU **không** nhanh hơn?

GPU mạnh nhờ làm **hàng nghìn phép tính song song**. Với dữ liệu nhỏ (mạng [2, 16, 16, 1], 400 mẫu như các bài trước), thời gian chép dữ liệu và khởi động GPU còn lớn hơn thời gian tính, nên CPU có thể **nhanh hơn**. GPU chỉ phát huy khi ma trận lớn: ảnh, văn bản, mạng nhiều triệu tham số, batch lớn.

---

## 5. Autograd: PyTorch tự tính đạo hàm

### 5.1. Ví dụ nhỏ nhất

L(w) = w² + 2w. Đạo hàm: L'(w) = 2w + 2. Tại w = 3: L'(3) = **8**.

```python
w = torch.tensor(3.0, requires_grad=True)   # "Hãy theo dõi đạo hàm theo w"
L = w**2 + 2*w                               # forward: PyTorch ghi lại từng phép tính
L.backward()                                 # backward: tính dL/dw
print(w.grad)
```

**Kết quả mẫu:**

```text
tensor(8.)
```

Ba bước:
1. `requires_grad=True`: đánh dấu tensor là **tham số cần học**.
2. Tính toán bình thường: PyTorch âm thầm dựng **đồ thị tính toán** (bài 3.4, mục 2).
3. `.backward()` trên **một số** (thường là loss): PyTorch đi ngược đồ thị, áp dụng quy tắc chuỗi, đặt kết quả vào `.grad` của mọi tham số.

### 5.2. Bẫy: gradient bị **cộng dồn**

```python
L = w**2 + 2*w
L.backward()                 # gọi backward lần 2 mà không xóa grad cũ
print("Cộng dồn:", w.grad)

w.grad.zero_()               # xóa gradient về 0
L = w**2 + 2*w
L.backward()
print("Sau khi xóa:", w.grad)
```

**Kết quả mẫu:**

```text
Cộng dồn: tensor(16.)
Sau khi xóa: tensor(8.)
```

PyTorch **cộng** gradient mới vào `.grad` cũ thay vì ghi đè (8 + 8 = 16). Thiết kế này có chủ đích (cho phép cộng gradient của nhiều batch, bài 3.6 mục 9), nhưng nghĩa là: **mỗi step phải xóa gradient**. Quên `zero_grad` là một trong những lỗi PyTorch phổ biến nhất: mô hình vẫn chạy, chỉ học sai.

### 5.3. Tắt theo dõi: `no_grad`, `detach`, `item`

```python
with torch.no_grad():                # trong khối này: không dựng đồ thị
    z = w * 2
print(z.requires_grad)               # False
print((w * 2).requires_grad)         # True: ngoài khối thì vẫn theo dõi
print((w * 2).detach().requires_grad)  # False: detach tách khỏi đồ thị
print(L.item(), type(L.item()))      # lấy giá trị thành số Python
```

**Kết quả mẫu:**

```text
False
True
False
15.0 <class 'float'>
```

| Công cụ | Dùng khi | Lý do |
|---|---|---|
| `with torch.no_grad():` | **Đánh giá** mô hình, **cập nhật** trọng số bằng tay | Không cần đạo hàm → nhanh hơn, ít bộ nhớ hơn |
| `.detach()` | Lấy giá trị của một tensor để vẽ/lưu mà không kéo theo đồ thị | Tránh giữ đồ thị trong bộ nhớ |
| `.item()` | In loss, ghi vào danh sách lịch sử | `lich_su.append(loss)` (không `.item()`) giữ cả đồ thị của mọi epoch → **tràn bộ nhớ** dần |

---

## 6. Kiểm chứng: autograd so với bảng tính tay

Dựng lại **đúng** mạng 2–2–1 của bài 3.3, khách hàng x = [1,0; 0,5], y = 1:

```python
W1 = torch.tensor([[0.5, -0.3], [0.2, 0.8]], requires_grad=True)
b1 = torch.tensor([0.1, 0.1], requires_grad=True)
W2 = torch.tensor([[0.6], [-0.4]], requires_grad=True)
b2 = torch.tensor([0.05], requires_grad=True)
x = torch.tensor([[1.0, 0.5]])
y = torch.tensor([[1.0]])

h = torch.relu(x @ W1 + b1)                                 # forward: giống hệt bài 3.3
p = torch.sigmoid(h @ W2 + b2)
L = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()

L.backward()                                                # MỘT dòng thay cho cả bài 3.4
print("p =", round(p.item(), 4), "| L =", round(L.item(), 4))
print("dW2 =", W2.grad.ravel(), "| db2 =", b2.grad)
print("dW1 =", W1.grad)
print("db1 =", b1.grad)
```

**Kết quả mẫu:**

```text
p = 0.5963 | L = 0.517
dW2 = tensor([-0.2826, -0.0807]) | db2 = tensor([-0.4037])
dW1 = tensor([[-0.2422,  0.1615],
        [-0.1211,  0.0807]])
db1 = tensor([-0.2422,  0.1615])
```

So với bảng ở bài 3.4 (mục 3.7):

| Tham số | Tính tay (bài 3.4) | Autograd |
|---|---|---|
| dW₂ | [−0,2826; −0,0807] | [−0,2826; −0,0807] ✓ |
| db₂ | −0,4037 | −0,4037 ✓ |
| dW₁ | [[−0,2422; 0,1615], [−0,1211; 0,0807]] | giống hệt ✓ |
| db₁ | [−0,2422; 0,1615] | giống hệt ✓ |

**Không có phép màu:** `L.backward()` làm **đúng** những bước bạn đã tính tay. Khác biệt duy nhất: nó làm được cho mạng hàng tỷ tham số, với **mọi** loại phép tính, không cần bạn viết công thức.

> Muốn "nhìn" đồ thị PyTorch đã dựng, thử `print(L.grad_fn)`. Bạn sẽ thấy `NegBackward0`, rồi `L.grad_fn.next_functions` dẫn về `MeanBackward0`... Mỗi nút là một phép tính trong forward, đúng như sơ đồ ở bài 3.4.

---

## 7. Viết lại `mini_nn` bằng tensor + autograd

### 7.1. Code

Ta giữ nguyên **cấu trúc** của `mini_nn`, nhưng bỏ hẳn hàm `backward` tự viết:

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# NumPy → tensor float32; nhãn reshape thành cột (n, 1) để khớp shape đầu ra
Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
ytr_t = torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte, dtype=torch.float32)

def khoi_tao_t(kich_thuoc, seed=42):
    rng = np.random.default_rng(seed)          # cùng cách sinh số như mini_nn để so sánh được
    params = {}
    for i in range(1, len(kich_thuoc)):
        W = rng.normal(0, 0.5, size=(kich_thuoc[i-1], kich_thuoc[i]))
        params[f"W{i}"] = torch.tensor(W, dtype=torch.float32, requires_grad=True)
        params[f"b{i}"] = torch.zeros(kich_thuoc[i], requires_grad=True)
    return params

def forward_t(X, params):
    so_lop = len(params) // 2
    A = X
    for i in range(1, so_lop + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = torch.sigmoid(Z) if i == so_lop else torch.relu(Z)
    return A                                    # không cần cache: autograd tự nhớ

def log_loss_t(P, y):
    P = P.clamp(1e-7, 1 - 1e-7)                 # clamp = np.clip
    return -(y * torch.log(P) + (1 - y) * torch.log(1 - P)).mean()

params = khoi_tao_t([2, 16, 16, 1])
lich_su = []
for epoch in range(300):
    P = forward_t(Xtr_t, params)                # 1. forward
    L = log_loss_t(P, ytr_t)                    # 2. loss
    lich_su.append(L.item())                    #    .item(): chỉ lưu con số
    L.backward()                                # 3. backward: autograd
    with torch.no_grad():                       # 4. cập nhật (SGD), không theo dõi đạo hàm
        for w in params.values():
            w -= 0.5 * w.grad
            w.grad.zero_()                      #    xóa gradient cho step sau

with torch.no_grad():
    acc = ((forward_t(Xte_t, params).ravel() >= 0.5).float() == yte_t).float().mean().item()
print([round(lich_su[i], 4) for i in [0, 10, 50, 100, 299]], "| acc test:", round(acc, 2))
```

**Kết quả mẫu:**

```text
[0.6165, 0.2884, 0.2547, 0.1811, 0.0659] | acc test: 0.99
```

### 7.2. So sánh với bản NumPy

Bài 3.5 (mục 4.2) huấn luyện **cùng mạng, cùng khởi tạo, SGD lr = 0,5, 300 epoch** bằng `mini_nn` NumPy: loss ở epoch 0/10/50/100/299 là **[0,616; 0,288; 0,255; 0,181; 0,066]**, acc test 0,99. Bản PyTorch cho **cùng đường loss** đến 3 chữ số thập phân. Hai cách, một kết quả.

| | `mini_nn` NumPy | PyTorch thủ công |
|---|---|---|
| Forward | Tự viết, phải lưu cache | Tự viết, **không cần cache** |
| Backward | Hàm `backward` ~15 dòng, phải gradient check | **`L.backward()`** |
| Cập nhật | `params[k] -= lr * grads[k]` | `w -= lr * w.grad` trong `no_grad` + `zero_grad` |
| GPU | Không | Thêm `.to(device)` |

Bài 3.9 sẽ thay nốt các phần tự viết còn lại bằng công cụ có sẵn: `nn.Linear` thay cho `khoi_tao`, `nn.BCEWithLogitsLoss` thay cho `log_loss_t`, `torch.optim.SGD/Adam` thay cho vòng cập nhật bằng tay.

---

## 8. Ba lỗi kinh điển và cách đọc thông báo lỗi

### 8.1. Lỗi shape

```python
torch.randn(4, 2) @ torch.randn(3, 5)
```

```text
RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x2 and 3x5)
```

**Đọc:** ma trận 1 có shape 4×2, ma trận 2 có 3×5. Số ở giữa (2 và 3) phải bằng nhau (bài 1.8). **Cách sửa:** in `.shape` của cả hai, kiểm tra W có đúng shape (lớp trước, lớp này) không (bài 3.2).

### 8.2. Lỗi dtype

```python
torch.randn(2, 2, dtype=torch.float64) @ torch.randn(2, 2)
```

```text
RuntimeError: expected m1 and m2 to have the same dtype, but got: double != float
```

**Đọc:** `double` = float64 (thường đến từ NumPy), `float` = float32 (mặc định của PyTorch). **Cách sửa:** `torch.tensor(n, dtype=torch.float32)` hoặc `t.float()`.

### 8.3. Lỗi device

```python
x = torch.randn(3, 4).to("cuda")
W = torch.randn(4, 2)                 # quên .to(device)
x @ W
```

```text
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
```

**Đọc:** một tensor ở GPU (`cuda:0`), một ở CPU. **Cách sửa:** `.to(device)` cho **mọi** tensor tham gia (dữ liệu, nhãn, trọng số). Từ bài 3.9, chỉ cần `model.to(device)` là mọi trọng số đi theo.

### 8.4. Quy trình gỡ lỗi chung

```text
  Gặp lỗi RuntimeError
     │
     ├── Đọc DÒNG CUỐI của thông báo lỗi (đó là lỗi thật, các dòng trên là đường đi)
     ├── In ra .shape, .dtype, .device của MỌI tensor trong dòng code bị lỗi
     └── So sánh với cái bạn mong đợi → sửa chỗ lệch
```

> **Lỗi thứ tư hay gặp trên Colab:** `CUDA out of memory`. Giảm batch size (bài 3.6, mục 7); dùng `torch.no_grad()` khi đánh giá; lưu loss bằng `.item()`; nếu vẫn lỗi thì `Runtime → Restart session`.

---

## 9. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Quên `zero_grad` | Loss dao động lạ, ngày càng tệ; gradient lớn dần | Xóa gradient mỗi step (`w.grad.zero_()`, bài 3.9: `optimizer.zero_grad()`) |
| Cập nhật trọng số ngoài `no_grad` | `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation` | Đặt phép cập nhật trong `with torch.no_grad():` |
| Lưu loss không `.item()` | Bộ nhớ tăng dần theo epoch, cuối cùng tràn | `lich_su.append(loss.item())` |
| Gọi `.numpy()` trên tensor GPU hoặc có gradient | `TypeError: can't convert cuda:0 device type tensor to numpy` hoặc lỗi về `requires_grad` | `t.detach().cpu().numpy()` |
| Dữ liệu float64 từ NumPy | Lỗi dtype `double != float` | Ép `dtype=torch.float32` khi tạo tensor |
| Nghĩ GPU luôn nhanh hơn | Mạng nhỏ chạy GPU chậm hơn CPU | GPU cho bài toán lớn; mạng nhỏ dùng CPU vẫn ổn |
| Đo thời gian GPU không `synchronize` | Thời gian đo được "nhanh vô lý" | `torch.cuda.synchronize()` trước khi dừng đồng hồ |

---

## 10. Ứng dụng trong thực tế

- **Nghiên cứu và sản phẩm:** phần lớn mô hình mới công bố có mã nguồn PyTorch. Hugging Face (bài NLP3.4) và YOLO của Ultralytics (bài CV3.3) đều xây trên PyTorch. Hiểu tensor, autograd là chìa khóa để đọc và sửa code của họ.
- **Tối ưu ngoài Deep Learning:** autograd tính đạo hàm cho **bất kỳ** hàm nào viết bằng tensor. Kỹ sư dùng nó để tối ưu giá bán, lịch sản xuất, hay tham số mô phỏng vật lý, không cần mạng nơ-ron.
- **Chuyển mô hình sang sản phẩm:** tensor trên CPU/GPU, `float32`/`float16`, là nền tảng để sau này đóng gói (TorchScript/ONNX, bài C.1) và tối ưu inference (quantization, bài C.6).

---

## 11. Tóm tắt

1. PyTorch = NumPy trên GPU + tự động tính đạo hàm.
2. Tensor: tạo, đổi shape, broadcasting giống NumPy. Dùng `float32` cho dữ liệu và trọng số.
3. `device = "cuda" if torch.cuda.is_available() else "cpu"`; mọi tensor của một phép tính phải cùng thiết bị.
4. Autograd: `requires_grad=True` → forward → `loss.backward()` → đọc `.grad`.
5. Gradient cộng dồn: mỗi step phải `zero_grad`.
6. `no_grad` khi đánh giá và khi tự cập nhật trọng số; `.item()` khi lưu loss; `.detach().cpu().numpy()` khi cần NumPy.
7. Gặp lỗi: in `.shape`, `.dtype`, `.device`.

```text
                          PyTorch
                             │
      ┌──────────────────────┼────────────────────────┐
   Tensor                 Autograd                  Device
   ≈ np.ndarray           requires_grad=True        "cuda" / "cpu"
   float32!               loss.backward() → .grad   .to(device) cho MỌI tensor
   .item() / .numpy()     zero_grad mỗi step        synchronize khi đo giờ
   view/reshape/@         no_grad khi đánh giá      OOM → giảm batch size
```

---

## 12. Bài tập

1. Tạo tensor `t = torch.arange(12.)`. Đổi thành shape (3, 4), lấy tổng theo hàng (`dim=1`), lấy cột cuối cùng, và chuyển cả ma trận về NumPy.
2. Dùng autograd tính đạo hàm của f(x) = x³ − 3x tại x = 2 (bài 1.9, bài tập 2). Kết quả có khớp công thức 3x² − 3 không?
3. Dùng autograd tính gradient của mạng 2–2–1 cho khách hàng x = [1,0; 0,5] nhưng **y = 0** (bài 3.4, bài tập 1). So với đáp án tính tay.
4. **Tìm lỗi:** đoạn code sau chạy không báo lỗi. Loss lúc đầu vẫn giảm, nhưng sau khoảng 50 epoch thì tăng vọt lên vài đơn vị. Vì sao?
```python
params = khoi_tao_t([2, 16, 16, 1])
for epoch in range(300):
    L = log_loss_t(forward_t(Xtr_t, params), ytr_t)
    L.backward()
    with torch.no_grad():
        for w in params.values():
            w -= 0.5 * w.grad
```
5. **Thử thách:** sửa code mục 7.1 để chạy trên GPU (dùng biến `device`). Sau đó tăng dữ liệu lên `make_moons(n_samples=200_000)` và mạng lên [2, 512, 512, 1]. Đo thời gian 50 epoch trên CPU và GPU. Mạng nhỏ ban đầu thì sao?

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. Code:
```python
t = torch.arange(12.).reshape(3, 4)
print(t.sum(dim=1))          # tensor([ 6., 22., 38.])
print(t[:, -1])              # tensor([ 3.,  7., 11.])
print(t.numpy())
```
2. Code:
```python
x = torch.tensor(2.0, requires_grad=True)
f = x**3 - 3*x
f.backward()
print(x.grad)                # tensor(9.)  ← khớp 3×2² − 3 = 9
```
3. Chỉ đổi `y = torch.tensor([[0.0]])` trong code mục 6. Kết quả: dW₂ = **[0,4174; 0,1193]**, db₂ = **0,5963**, dW₁ = **[[0,3578; −0,2385], [0,1789; −0,1193]]**, db₁ = **[0,3578; −0,2385]**. Khớp với đáp án bài 3.4. ✓
4. Thiếu **`w.grad.zero_()`**. Gradient của mỗi epoch bị **cộng dồn** vào gradient của mọi epoch trước: sau 100 epoch, "gradient" là tổng của 100 gradient. Lúc đầu, các gradient cùng hướng nên tổng của chúng hoạt động giống Momentum, loss vẫn giảm (kết quả mẫu: 0,616 → 0,065 ở epoch 50). Nhưng tổng ngày càng lớn, bước cập nhật ngày càng dài, và mô hình nổ (loss 3,75 ở epoch 100, 7,78 ở epoch 299). Thêm `w.grad.zero_()` sau dòng cập nhật. Lỗi này nguy hiểm vì **lúc đầu trông có vẻ chạy tốt**.
5. Gợi ý:
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
Xtr_t, ytr_t = Xtr_t.to(device), ytr_t.to(device)
params = {k: v.detach().to(device).requires_grad_() for k, v in khoi_tao_t([2, 512, 512, 1]).items()}
# ... vòng lặp như mục 7.1; đo bằng time.perf_counter() và torch.cuda.synchronize()
```
   Lưu ý: phải đưa tensor sang GPU **trước** khi bật `requires_grad_()`, để tham số trên GPU là "lá" (leaf) của đồ thị, có `.grad` riêng. Với dữ liệu lớn và mạng lớn, GPU nhanh hơn CPU nhiều lần. Với mạng nhỏ [2, 16, 16, 1] trên 400 mẫu, GPU **không nhanh hơn**, có khi còn chậm hơn CPU (mục 4.3).

---

## 13. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| PyTorch khác NumPy ở hai điểm lớn nào? | Chạy được trên GPU; tự động tính đạo hàm (autograd). |
| dtype nên dùng cho dữ liệu và trọng số? | float32. |
| Mẫu code chọn thiết bị? | `device = "cuda" if torch.cuda.is_available() else "cpu"`. |
| Ba bước dùng autograd? | `requires_grad=True` → tính loss → `loss.backward()` rồi đọc `.grad`. |
| Vì sao phải zero_grad mỗi step? | PyTorch cộng dồn gradient vào `.grad` thay vì ghi đè. |
| `torch.no_grad()` dùng khi nào? | Khi đánh giá mô hình và khi tự cập nhật trọng số. |
| Lưu loss vào danh sách thế nào cho đúng? | `loss.item()` (không lưu tensor, tránh giữ đồ thị). |
| Đưa tensor GPU có gradient về NumPy? | `t.detach().cpu().numpy()`. |
| Lỗi `double != float` nghĩa là gì? | Trộn float64 với float32; ép về float32. |
| Gặp RuntimeError trong PyTorch, in gì đầu tiên? | `.shape`, `.dtype`, `.device` của các tensor trong dòng lỗi. |

**Bài tiếp theo:** 3.9 – PyTorch: Dataset/DataLoader, vòng lặp huấn luyện, lưu/tải mô hình.
