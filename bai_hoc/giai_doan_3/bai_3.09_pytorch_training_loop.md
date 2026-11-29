# Bài 3.9 – PyTorch: Dataset/DataLoader, vòng lặp huấn luyện, lưu/tải mô hình

> **Giai đoạn 3 – Deep Learning nền tảng** · Thời lượng: 2 buổi · Hình thức mở đầu: *Câu chuyện*

## 🎯 Sau bài này bạn sẽ

- Xây mô hình bằng `nn.Module`, `nn.Linear`, `nn.Sequential`, và đếm được số tham số.
- Đưa dữ liệu vào mô hình bằng `Dataset` và `DataLoader`.
- Viết **vòng lặp huấn luyện chuẩn 5 bước** và vòng đánh giá với `model.train()` / `model.eval()` / `torch.no_grad()`.
- Chọn đúng hàm loss có sẵn, đặc biệt `nn.CrossEntropyLoss` (nhận **logits**).
- **Lưu và tải** mô hình bằng `state_dict` và checkpoint; huấn luyện tiếp từ checkpoint.
- Áp dụng 3 thói quen của người làm thật: **cố định seed**, **cho mô hình học thuộc 1 batch** để kiểm tra code, **ghi log** từng thí nghiệm.
- Có một **bộ khung huấn luyện** dùng lại được cho Project 2 và các nhánh CV/NLP.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 5 (câu chuyện, nn.Module, Dataset/DataLoader, hàm loss).
- **Buổi 2:** Mục 6 → 13 (vòng lặp huấn luyện, dự án giá nhà, lưu/tải, thói quen tốt, bài tập).

---

## 1. Câu chuyện: 8 tiếng biến mất

Minh, một bạn sinh viên năm cuối, huấn luyện mô hình phân loại ảnh cho đồ án tốt nghiệp trên Google Colab. Mỗi epoch mất 20 phút. Minh bấm chạy 30 epoch lúc 10 giờ tối rồi đi ngủ.

Sáng hôm sau, màn hình hiện: **"Runtime disconnected"**. Colab đã ngắt kết nối lúc 6 giờ sáng (Colab miễn phí giới hạn thời gian chạy và ngắt khi không có tương tác). Toàn bộ trọng số chỉ nằm trong RAM của máy ảo, và giờ đã **mất sạch**. 8 tiếng huấn luyện, không còn gì.

Minh mắc ba sai lầm:
1. **Không lưu checkpoint** (bản lưu giữa chừng) sau mỗi epoch.
2. Lưu (nếu có) vào ổ đĩa **tạm** của Colab, thay vì Google Drive.
3. Không có cách **huấn luyện tiếp** từ chỗ dừng.

Cuối bài này, bạn sẽ có một vòng lặp huấn luyện **không bao giờ mất 8 tiếng như vậy**.

---

## 2. `nn.Module`: cách PyTorch tổ chức mô hình

### 2.1. Từ `mini_nn` sang PyTorch

| `mini_nn` (bài 3.3–3.7) | PyTorch |
|---|---|
| `khoi_tao([8, 64, 64, 1])` | `nn.Linear(8, 64)`, `nn.Linear(64, 64)`, `nn.Linear(64, 1)` |
| `relu(Z)` | `nn.ReLU()` |
| `forward(X, params)` | `model(X)` |
| `backward(...)` | `loss.backward()` |
| `Adam(lr).step(params, grads)` | `torch.optim.Adam(model.parameters(), lr)` rồi `.step()` |
| `training=True/False` | `model.train()` / `model.eval()` |
| `params` (dict) | `model.state_dict()` |

### 2.2. `nn.Sequential`: xếp các lớp nối tiếp

```python
import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(8, 64),      # lớp ẩn 1: 8 đặc trưng → 64 nơ-ron
    nn.ReLU(),
    nn.Linear(64, 64),     # lớp ẩn 2
    nn.ReLU(),
    nn.Linear(64, 1),      # lớp ra: 1 giá trị (hồi quy), không có hàm kích hoạt (bài 3.2)
)
print(model)
print("Tổng tham số:", sum(p.numel() for p in model.parameters()))
for ten, p in model.named_parameters():
    print(ten, tuple(p.shape))
```

**Kết quả mẫu:**

```text
Sequential(
  (0): Linear(in_features=8, out_features=64, bias=True)
  (1): ReLU()
  (2): Linear(in_features=64, out_features=64, bias=True)
  (3): ReLU()
  (4): Linear(in_features=64, out_features=1, bias=True)
)
Tổng tham số: 4801
0.weight (64, 8)
0.bias (64,)
2.weight (64, 64)
2.bias (64,)
4.weight (1, 64)
4.bias (1,)
```

**Kiểm tra bằng tay** (bài 3.2): (8×64 + 64) + (64×64 + 64) + (64×1 + 1) = 576 + 4160 + 65 = **4801** ✓.

> ⚠️ **Chú ý shape:** `0.weight` có shape **(64, 8)**, tức **(ra, vào)**, ngược với quy ước (vào, ra) của `mini_nn`. PyTorch lưu W theo kiểu (ra, vào) và tính `X @ W.T + b`. Kết quả hoàn toàn giống nhau, chỉ khác cách lưu. Khi đọc trọng số của một lớp `nn.Linear`, nhớ điều này.

Ngoài ra, `nn.Linear` đã **tự khởi tạo trọng số hợp lý** (một biến thể của Kaiming/He, bài 3.7). Bạn không cần viết `khoi_tao` nữa.

### 2.3. Tự viết class kế thừa `nn.Module`

`nn.Sequential` đủ cho mạng "thẳng hàng". Khi cần linh hoạt hơn (nhiều nhánh, xử lý đặc biệt), ta tự viết class:

```python
class MLP(nn.Module):
    def __init__(self, so_vao, so_an, so_ra, p_drop=0.0):
        super().__init__()                       # bắt buộc: khởi tạo phần "nn.Module"
        self.lop1 = nn.Linear(so_vao, so_an)     # khai báo các lớp có tham số trong __init__
        self.lop2 = nn.Linear(so_an, so_an)
        self.lop_ra = nn.Linear(so_an, so_ra)
        self.drop = nn.Dropout(p_drop)           # Dropout (bài 3.7): tự tắt khi model.eval()

    def forward(self, x):                        # mô tả dữ liệu đi qua các lớp thế nào
        x = self.drop(torch.relu(self.lop1(x)))
        x = self.drop(torch.relu(self.lop2(x)))
        return self.lop_ra(x)

mlp = MLP(8, 64, 1)
x = torch.randn(5, 8)                            # batch 5 mẫu
print(mlp(x).shape)                              # gọi model(x), KHÔNG gọi model.forward(x)
```

**Kết quả mẫu:**

```text
torch.Size([5, 1])
```

**Quy tắc:**
- Lớp nào có tham số (Linear, BatchNorm...) thì khai báo trong `__init__` và gán vào `self.`. PyTorch tự tìm thấy chúng qua `model.parameters()`.
- Luôn gọi `model(x)`, không gọi `model.forward(x)` trực tiếp (gọi `model(x)` còn chạy thêm các cơ chế nội bộ của PyTorch).
- Bạn đã học class ở bài 1.2. `MLP(nn.Module)` nghĩa là `MLP` **kế thừa** mọi khả năng của `nn.Module`.

---

## 3. `Dataset` và `DataLoader`

### 3.1. Vai trò

```text
   Dataset                         DataLoader                         Vòng lặp huấn luyện
   "Cho tôi mẫu thứ i"   ───►      gom mẫu thành batch,     ───►      for Xb, yb in loader:
   __len__, __getitem__            xáo trộn mỗi epoch                     ...
```

- **Dataset** trả lời hai câu hỏi: có bao nhiêu mẫu (`__len__`), mẫu thứ i là gì (`__getitem__`).
- **DataLoader** làm đúng việc của `iterate_minibatches` ở bài 3.6: chia batch, xáo trộn mỗi epoch, và còn đọc dữ liệu song song bằng nhiều tiến trình nếu cần.

### 3.2. Chuẩn bị dữ liệu giá nhà California

Dữ liệu quen thuộc từ bài 1.12 và Project 1. Lần này dùng bản có sẵn trong Scikit-learn: 8 đặc trưng, cột đích là giá nhà trung vị theo đơn vị **100.000 USD**.

```python
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = fetch_california_housing(as_frame=True).frame
df = df[df["MedHouseVal"] < 5].copy()                 # bỏ các khu bị giới hạn trần giá (bài 1.12)
X = df.drop(columns="MedHouseVal").values.astype(np.float32)   # float32 cho PyTorch (bài 3.8)
y = df["MedHouseVal"].values.astype(np.float32)

# Chia 70% train, 15% validation, 15% test
Xtr, Xtam, ytr, ytam = train_test_split(X, y, test_size=0.3, random_state=42)
Xval, Xte, yval, yte = train_test_split(Xtam, ytam, test_size=0.5, random_state=42)
print(len(Xtr), len(Xval), len(Xte))

sc = StandardScaler().fit(Xtr)                         # chuẩn hóa: fit CHỈ trên train (bài 1.11)
Xtr_s, Xval_s, Xte_s = [sc.transform(a).astype(np.float32) for a in (Xtr, Xval, Xte)]
```

**Kết quả mẫu:**

```text
13753 2947 2948
```

### 3.3. Viết Dataset

```python
from torch.utils.data import Dataset, DataLoader

class NhaDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)                       # (n, 8) float32
        self.y = torch.tensor(y).reshape(-1, 1)        # (n, 1): khớp shape đầu ra của mô hình
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.y[i]                    # một cặp (đặc trưng, nhãn)

ds_train = NhaDataset(Xtr_s, ytr)
print(len(ds_train))
print(ds_train[0])
```

**Kết quả mẫu:**

```text
13753
(tensor([-0.4192, -0.9954,  0.1740,  0.1829, -0.5785, -0.0838, -0.1211, -0.6451]), tensor([2.7810]))
```

### 3.4. DataLoader

```python
train_loader = DataLoader(ds_train, batch_size=64, shuffle=True)      # train: XÁO TRỘN (bài 3.6)
val_loader   = DataLoader(NhaDataset(Xval_s, yval), batch_size=256)   # val: không cần xáo
test_loader  = DataLoader(NhaDataset(Xte_s, yte), batch_size=256)

Xb, yb = next(iter(train_loader))                  # lấy thử 1 batch
print(Xb.shape, yb.shape, "| số batch mỗi epoch:", len(train_loader))
```

**Kết quả mẫu:**

```text
torch.Size([64, 8]) torch.Size([64, 1]) | số batch mỗi epoch: 215
```

⌈13.753 / 64⌉ = 215 batch mỗi epoch, đúng công thức bài 3.6. ✓

> **Dataset lớn hơn RAM?** Với ảnh, `__getitem__` thường **đọc từ ổ đĩa** đúng một ảnh khi được gọi, thay vì nạp hết vào bộ nhớ từ đầu. `torchvision` có sẵn Dataset cho MNIST, CIFAR... (Project 2, bài 3.13).

---

## 4. Hàm loss có sẵn

| Bài toán | Lớp ra (trong mô hình) | Loss PyTorch | Nhãn y |
|---|---|---|---|
| Hồi quy | Không có hàm kích hoạt | `nn.MSELoss()` hoặc `nn.L1Loss()` (MAE) | float, shape (n, 1) |
| Nhị phân | **Không có sigmoid** | `nn.BCEWithLogitsLoss()` | float 0/1, shape (n, 1) |
| Nhiều lớp | **Không có softmax** | `nn.CrossEntropyLoss()` | **int64** (chỉ số lớp), shape (n,) |

### 4.1. `CrossEntropyLoss` nhận logits

Đây là điểm gây nhầm lẫn **nhiều nhất** với người mới. `nn.CrossEntropyLoss` **tự làm softmax bên trong**, theo cách ổn định về số học (bài 3.2, mục 6.4). Vì vậy:
- Lớp cuối của mô hình xuất **logits** (điểm thô), **không** thêm softmax.
- Nhãn là **chỉ số lớp** kiểu `int64` (0, 1, 2...), **không** phải one-hot.

```python
ce = nn.CrossEntropyLoss()
logits = torch.tensor([[2.0, 1.0, 0.1],      # ví dụ bình luận ở bài 3.2
                       [0.5, 2.5, 0.0]])
nhan = torch.tensor([0, 1])                  # bình luận 1: lớp 0; bình luận 2: lớp 1

print("Đúng:", round(ce(logits[:1], nhan[:1]).item(), 3))               # chỉ bình luận 1
print("Đúng (2 mẫu):", round(ce(logits, nhan).item(), 3))
print("SAI (softmax 2 lần):", round(ce(torch.softmax(logits, dim=1), nhan).item(), 3))
```

**Kết quả mẫu:**

```text
Đúng: 0.417
Đúng (2 mẫu): 0.307
SAI (softmax 2 lần): 0.738
```

- Bình luận 1 cho loss **0,417**, đúng bằng −log(0,659) đã tính tay ở bài 3.5. ✓
- Nếu thêm softmax trong mô hình rồi đưa vào `CrossEntropyLoss`, softmax bị áp **hai lần**: loss sai (0,738), gradient bị "bóp" lại, mô hình học rất chậm. Code **không báo lỗi**, nên rất khó phát hiện.
- Muốn xem xác suất khi **dự đoán**: tự gọi `torch.softmax(logits, dim=1)` sau khi có đầu ra.

### 4.2. `BCEWithLogitsLoss`: tương tự cho nhị phân

```python
bce = nn.BCEWithLogitsLoss()
print(round(bce(torch.tensor([[0.39]]), torch.tensor([[1.0]])).item(), 4))   # z₂ = 0,39 của mạng 2–2–1
```

**Kết quả mẫu:**

```text
0.517
```

Đúng bằng L = 0,5170 ở bài 3.3. ✓ Hàm này gộp sigmoid + log loss trong một bước, ổn định hơn tự tính `torch.log(torch.sigmoid(z))` (không bao giờ ra log(0)).

---

## 5. Optimizer có sẵn

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)                    # bài 3.5
# optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)   # bài 3.7
```

- `model.parameters()` đưa **mọi** trọng số và bias cho optimizer quản lý.
- Ba phương thức cần nhớ: `optimizer.zero_grad()` (xóa gradient cũ, bài 3.8), `optimizer.step()` (cập nhật), `optimizer.state_dict()` (trạng thái nội bộ, ví dụ m và s của Adam, cần khi lưu checkpoint).
- Giảm lr theo thời gian (bài 3.5, mục 5.3): `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=so_epoch)`, gọi `scheduler.step()` cuối mỗi epoch.

---

## 6. Vòng lặp huấn luyện chuẩn

### 6.1. Năm bước của một step

```python
def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()                                # chế độ train: Dropout/BatchNorm hoạt động (bài 3.7)
    tong_loss, n = 0.0, 0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)    # dữ liệu cùng thiết bị với mô hình (bài 3.8)
        pred = model(Xb)                         # 1. forward
        loss = loss_fn(pred, yb)                 # 2. tính loss
        optimizer.zero_grad()                    # 3. xóa gradient cũ
        loss.backward()                          # 4. backward
        optimizer.step()                         # 5. cập nhật trọng số
        tong_loss += loss.item() * len(Xb)       # cộng dồn để tính loss trung bình cả epoch
        n += len(Xb)
    return tong_loss / n
```

**Năm bước thuộc lòng:** forward → loss → `zero_grad` → `backward` → `step`. Mọi mô hình PyTorch, từ MLP nhỏ đến mô hình ngôn ngữ lớn, đều có 5 dòng này ở trung tâm.

### 6.2. Vòng đánh giá

```python
def evaluate(model, loader, loss_fn, device):
    model.eval()                                 # chế độ eval: tắt Dropout, BatchNorm dùng running mean
    tong_loss, tong_mae, n = 0.0, 0.0, 0
    with torch.no_grad():                        # không dựng đồ thị: nhanh hơn, ít bộ nhớ (bài 3.8)
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            pred = model(Xb)
            tong_loss += loss_fn(pred, yb).item() * len(Xb)
            tong_mae += (pred - yb).abs().sum().item()
            n += len(Xb)
    return tong_loss / n, tong_mae / n           # MSE và MAE trung bình
```

| | `train_one_epoch` | `evaluate` |
|---|---|---|
| Chế độ | `model.train()` | `model.eval()` |
| Đạo hàm | Có | `torch.no_grad()` |
| Cập nhật trọng số | Có (`step`) | **Không** |
| Xáo trộn dữ liệu | Có | Không cần |

> **Hai cặp hay bị nhầm:** `model.eval()` đổi **hành vi** của các lớp (Dropout, BatchNorm), còn `torch.no_grad()` tắt **việc ghi đồ thị**. Chúng làm hai việc khác nhau. Khi đánh giá, **cần cả hai**.

---

## 7. Thói quen 1: cho mô hình học thuộc 1 batch

**Trước khi** huấn luyện lâu, kiểm tra nhanh xem code có học được không: lấy **một batch** nhỏ, huấn luyện lặp đi lặp lại trên đúng batch đó. Một mô hình đủ lớn với code đúng **phải** đưa loss về gần 0.

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

Xb, yb = next(iter(DataLoader(ds_train, batch_size=32, shuffle=True)))   # 1 batch, 32 mẫu
for buoc in range(1001):
    loss = loss_fn(model(Xb), yb)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if buoc in [0, 100, 300, 1000]:
        print(buoc, round(loss.item(), 5))
```

**Kết quả mẫu:**

```text
0 4.48784
100 0.31152
300 0.06871
1000 0.0
```

Loss về 0: forward, loss, backward, optimizer đều nối đúng. Nếu loss **không** giảm về gần 0 trên 1 batch, chắc chắn có lỗi (quên `zero_grad`, sai shape nhãn, lớp ra có hàm kích hoạt sai...). Tìm lỗi trên 32 mẫu mất **vài giây**, còn phát hiện sau khi chạy hết 8 tiếng thì mất **8 tiếng**.

---

## 8. Dự án nhỏ: dự đoán giá nhà bằng PyTorch

### 8.1. Cố định seed và chọn thiết bị

```python
import random

def co_dinh_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                     # cả CPU và GPU
co_dinh_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
```

Cố định seed giúp **lặp lại được** kết quả: khởi tạo trọng số, thứ tự xáo trộn đều giống nhau mỗi lần chạy. Trên GPU, một số phép tính vẫn có thể lệch rất nhỏ giữa các lần chạy, đó là bình thường.

### 8.2. Vòng lặp đầy đủ: Early Stopping + checkpoint + log

```python
import csv

model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_val, patience, dem = float("inf"), 20, 0
with open("log_gia_nha.csv", "w", newline="") as f:
    ghi = csv.writer(f)
    ghi.writerow(["epoch", "train_loss", "val_loss", "val_mae"])
    for epoch in range(1, 301):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_mae = evaluate(model, val_loader, loss_fn, device)
        ghi.writerow([epoch, train_loss, val_loss, val_mae])            # thói quen 2: ghi log

        if val_loss < best_val:                                         # Early Stopping (bài 3.7)
            best_val, dem = val_loss, 0
            torch.save({"epoch": epoch,                                 # thói quen 3: checkpoint
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_loss": val_loss}, "best.pt")
        else:
            dem += 1

        if epoch in [1, 5, 10, 20, 50, 100] or dem >= patience:
            print(f"epoch {epoch:>3} | train {train_loss:.4f} | val {val_loss:.4f} | val MAE {val_mae * 100:.1f} nghìn USD")
        if dem >= patience:
            print("Dừng sớm ở epoch", epoch)
            break
```

**Kết quả mẫu** (khoảng 1 phút trên CPU):

```text
epoch   1 | train 1.0145 | val 0.4275 | val MAE 48.0 nghìn USD
epoch   5 | train 0.2934 | val 0.3165 | val MAE 41.1 nghìn USD
epoch  10 | train 0.2646 | val 0.2916 | val MAE 39.5 nghìn USD
epoch  20 | train 0.2339 | val 0.2532 | val MAE 35.2 nghìn USD
epoch  50 | train 0.2094 | val 0.2471 | val MAE 36.2 nghìn USD
epoch 100 | train 0.1907 | val 0.2251 | val MAE 32.8 nghìn USD
epoch 117 | train 0.1853 | val 0.2275 | val MAE 33.0 nghìn USD
Dừng sớm ở epoch 117
```

Val loss tốt nhất ở **epoch 97**. Sau 20 epoch không cải thiện, vòng lặp dừng ở epoch 117. File `best.pt` giữ trọng số của epoch 97.

> Đơn vị: y tính bằng 100.000 USD, nên MAE 0,328 = **32,8 nghìn USD**. Nhân 100 để đổi sang nghìn USD.

### 8.3. Tải mô hình tốt nhất và đánh giá trên test (một lần)

```python
checkpoint = torch.load("best.pt")
model_tot = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
model_tot.load_state_dict(checkpoint["model_state"])      # nạp trọng số vào một mô hình CÙNG kiến trúc
model_tot.to(device)
print("Checkpoint của epoch", checkpoint["epoch"])

test_loss, test_mae = evaluate(model_tot, test_loader, loss_fn, device)
print(f"TEST: MAE = {test_mae * 100:.1f} nghìn USD")
```

**Kết quả mẫu:**

```text
Checkpoint của epoch 97
TEST: MAE = 33.3 nghìn USD
```

### 8.4. So sánh với ML cổ điển

Cùng cách chia dữ liệu, cùng chuẩn hóa:

```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

for ten, mh in [("Linear Regression", LinearRegression()),
                ("Gradient Boosting", HistGradientBoostingRegressor(random_state=42))]:
    mh.fit(Xtr_s, ytr)
    print(f"{ten:<18}: MAE test = {mean_absolute_error(yte, mh.predict(Xte_s)) * 100:.1f} nghìn USD")
```

**Kết quả mẫu:**

```text
Linear Regression : MAE test = 48.1 nghìn USD
Gradient Boosting : MAE test = 29.8 nghìn USD
```

| Mô hình | MAE test (nghìn USD) |
|---|---|
| Mốc: đoán trung bình | khoảng 78 |
| Linear Regression | 48,1 |
| **MLP PyTorch** | **33,3** |
| Gradient Boosting (`HistGradientBoostingRegressor`, họ hàng của LightGBM, bài 2.11) | **29,8** |

**Đọc kết quả:**
- MLP **tốt hơn hẳn** Linear Regression (33,3 so với 48,1): mạng nơ-ron học được quan hệ phi tuyến.
- Nhưng Gradient Boosting **vẫn thắng** MLP, chỉ với 2 dòng code và vài giây huấn luyện. Với **dữ liệu dạng bảng**, đây là kết quả rất thường gặp (bài 2.11). Deep Learning vượt trội khi dữ liệu là **ảnh, âm thanh, văn bản**. Project 2 (phần mở rộng c) sẽ kiểm chứng điều này một lần nữa trên dữ liệu tín dụng.
- (Project 1 có MAE khoảng 26 nghìn USD vì đã thêm các đặc trưng tự tạo ở bài 2.16. Ở đây ta chỉ dùng 8 cột gốc.)

### 8.5. Dự đoán cho một căn nhà mới

```python
nha_moi = np.array([[8.3, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]], dtype=np.float32)
model_tot.eval()
with torch.no_grad():
    x = torch.tensor(sc.transform(nha_moi), dtype=torch.float32).to(device)   # chuẩn hóa bằng scaler của train
    print(f"Giá dự đoán: {model_tot(x).item() * 100:.0f} nghìn USD")
```

**Kết quả mẫu:**

```text
Giá dự đoán: 391 nghìn USD
```

**Ba thứ phải đi cùng nhau khi bàn giao:** kiến trúc mô hình (code), trọng số (`best.pt`), và **scaler** đã fit trên train (lưu bằng joblib, bài 2.17). Thiếu scaler, mô hình nhận dữ liệu chưa chuẩn hóa và dự đoán vô nghĩa.

---

## 9. Lưu và tải: chi tiết

### 9.1. `state_dict` là gì?

`model.state_dict()` là một **dict**: tên tham số → tensor trọng số. Giống hệt `params` của `mini_nn`.

```python
print(list(model_tot.state_dict().keys()))
```

**Kết quả mẫu:**

```text
['0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias']
```

### 9.2. Ba mức lưu

| Mức | Lưu gì | Dùng khi |
|---|---|---|
| Chỉ trọng số | `torch.save(model.state_dict(), "w.pt")` | Bàn giao mô hình để dự đoán |
| **Checkpoint** | Trọng số + `optimizer.state_dict()` + epoch + chỉ số | Huấn luyện tiếp sau khi bị ngắt |
| Cả object mô hình | `torch.save(model, "m.pt")` | **Không khuyến khích**: phụ thuộc chặt vào code, dễ hỏng khi đổi phiên bản |

### 9.3. Huấn luyện tiếp từ checkpoint

Cứu câu chuyện của Minh:

```python
checkpoint = torch.load("best.pt")
model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.load_state_dict(checkpoint["model_state"])
optimizer.load_state_dict(checkpoint["optimizer_state"])   # khôi phục cả m, s của Adam
epoch_bat_dau = checkpoint["epoch"] + 1

for epoch in range(epoch_bat_dau, epoch_bat_dau + 10):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    # ... đánh giá, lưu checkpoint như mục 8.2
```

Vì sao lưu cả optimizer? Adam có "trí nhớ" (m, s ở bài 3.5). Nếu chỉ tải trọng số, Adam bắt đầu lại từ m = s = 0, những step đầu có thể đi lệch.

### 9.4. Lưu lên Google Drive trên Colab

```python
from google.colab import drive
drive.mount("/content/drive")                              # cấp quyền truy cập Drive
duong_dan = "/content/drive/MyDrive/checkpoints/best.pt"   # nhớ tạo thư mục checkpoints trước
torch.save({...}, duong_dan)                               # ổ Drive không mất khi Colab ngắt kết nối
```

> Tải checkpoint lưu từ GPU lên máy không có GPU: `torch.load("best.pt", map_location="cpu")`.

---

## 10. Bộ khung huấn luyện để dùng lại

Gom lại thành một "template" cho mọi bài sau (Project 2, CV, NLP):

```text
  co_dinh_seed(42); device = ...
  Dataset → DataLoader (train: shuffle=True)
  model = ... .to(device)
  loss_fn, optimizer (, scheduler)

  ✔ Kiểm tra: học thuộc 1 batch → loss về ~0

  for epoch:
      train_loss = train_one_epoch(...)        # model.train(), 5 bước
      val_loss, metric = evaluate(...)          # model.eval() + no_grad
      ghi log CSV
      val tốt hơn → torch.save(checkpoint)      # lên Drive nếu dùng Colab
      hết patience → dừng
  tải best.pt → đánh giá test MỘT lần → lưu model + scaler/tiền xử lý
```

Với **phân loại**, chỉ cần đổi 3 chỗ: lớp ra có số nơ-ron = số lớp, `loss_fn = nn.CrossEntropyLoss()`, nhãn kiểu `int64` shape (n,), và trong `evaluate` tính accuracy bằng `pred.argmax(dim=1) == yb`.

---

## 11. Lỗi thường gặp và hiểu lầm phổ biến

| Lỗi / hiểu lầm | Cách nhận biết | Cách sửa |
|---|---|---|
| Thêm softmax/sigmoid trước `CrossEntropyLoss`/`BCEWithLogitsLoss` | Học rất chậm, loss cao bất thường, không báo lỗi | Lớp ra xuất logits; softmax chỉ khi cần xem xác suất |
| Nhãn sai kiểu cho `CrossEntropyLoss` | `expected scalar type Long but found Float` | `torch.tensor(y, dtype=torch.long)`, shape (n,) |
| Nhãn hồi quy shape (n,) với đầu ra (n, 1) | Cảnh báo "Using a target size that is different to the input size"; loss sai do broadcasting | `y.reshape(-1, 1)` |
| Quên `model.eval()` khi đánh giá | Kết quả đánh giá thay đổi mỗi lần chạy (có Dropout) | Luôn `model.eval()` + `torch.no_grad()` |
| Quên `model.train()` khi quay lại huấn luyện | Dropout không hoạt động sau lần đánh giá đầu tiên | Gọi `model.train()` đầu mỗi epoch (như `train_one_epoch`) |
| Lưu `best = model.state_dict()` không sao chép | "Mô hình tốt nhất" thực ra là của epoch cuối | Lưu ra file, hoặc `copy.deepcopy(model.state_dict())` |
| Chỉ lưu trọng số, quên scaler | Dự đoán dữ liệu mới vô nghĩa | Lưu scaler/tiền xử lý cùng mô hình |
| Lưu checkpoint vào ổ tạm của Colab | Mất hết khi bị ngắt kết nối | Lưu vào Google Drive |

---

## 12. Ứng dụng trong thực tế

- **Huấn luyện mô hình lớn:** các công ty huấn luyện mô hình nhiều ngày, nhiều tuần trên hàng trăm GPU. Checkpoint định kỳ là bắt buộc: phần cứng hỏng là chuyện thường ngày, và người ta luôn huấn luyện tiếp từ checkpoint gần nhất.
- **Fine-tuning:** khi dùng mô hình có sẵn (Transfer Learning ở bài CV2.5, Hugging Face ở bài NLP3.5), bạn `load_state_dict` trọng số người khác đã huấn luyện, rồi chạy tiếp đúng vòng lặp 5 bước của bài này trên dữ liệu của mình.
- **Theo dõi thí nghiệm:** file log CSV hôm nay sẽ được thay bằng MLflow hoặc Weights & Biases ở bài C.5. Ý tưởng giữ nguyên: mỗi lần chạy ghi lại cấu hình và chỉ số để so sánh, không dựa vào trí nhớ.

---

## 13. Tóm tắt

1. Mô hình = `nn.Sequential` hoặc class kế thừa `nn.Module` (khai báo lớp trong `__init__`, viết `forward`).
2. `nn.Linear` lưu W shape (ra, vào), tự khởi tạo hợp lý.
3. `Dataset` (`__len__`, `__getitem__`) + `DataLoader` (batch, shuffle).
4. Loss: `MSELoss` (hồi quy), `BCEWithLogitsLoss` (nhị phân), `CrossEntropyLoss` (nhiều lớp, nhận logits, nhãn int64).
5. 5 bước: forward → loss → `zero_grad` → `backward` → `step`. Đánh giá: `model.eval()` + `no_grad`.
6. Checkpoint = trọng số + optimizer + epoch; lưu lên Drive; tải bằng `load_state_dict`.
7. Thói quen: seed, học thuộc 1 batch, ghi log, test một lần.

```text
                      Vòng lặp huấn luyện PyTorch
                                 │
   ┌──────────────┬──────────────┼───────────────┬───────────────────┐
 Dữ liệu        Mô hình        Huấn luyện       Đánh giá           Lưu trữ
 Dataset        nn.Module      model.train()    model.eval()       state_dict
 DataLoader     nn.Linear      5 bước           no_grad            checkpoint + optimizer
 shuffle train  (ra, vào)      zero_grad!       test 1 lần         Drive, scaler
```

---

## 14. Bài tập

1. Viết class `MLP` (mục 2.3) với 3 lớp ẩn, mỗi lớp 32 nơ-ron, đầu vào 8, đầu ra 1. Đếm số tham số bằng code và bằng tay.
2. Đổi `nn.MSELoss()` thành `nn.L1Loss()` (tối ưu trực tiếp MAE) trong mục 8.2. MAE test thay đổi thế nào?
3. **Tìm lỗi:** đoạn code phân loại 3 lớp sau chạy được nhưng học rất chậm. Có 2 lỗi.
```python
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3), nn.Softmax(dim=1))
loss_fn = nn.CrossEntropyLoss()
for Xb, yb in loader:
    loss = loss_fn(model(Xb), yb)
    loss.backward()
    optimizer.step()
```
4. Thêm `nn.Dropout(0.2)` sau mỗi ReLU, và đổi optimizer thành `AdamW(lr=1e-3, weight_decay=1e-2)`. Huấn luyện lại giá nhà. So sánh MAE test với 33,3.
5. **Thử thách:** dữ liệu hoa Iris (`sklearn.datasets.load_iris`, 150 mẫu, 4 đặc trưng, 3 loài). Dùng bộ khung ở mục 10 để huấn luyện mạng phân loại [4, 16, 3] với `CrossEntropyLoss`. Chia 60/20/20, in accuracy test. Nhớ: nhãn `int64` shape (n,), lớp ra **không** softmax, accuracy tính bằng `argmax`.

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. Code:
```python
class MLP3(nn.Module):
    def __init__(self):
        super().__init__()
        self.mang = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.mang(x)
print(sum(p.numel() for p in MLP3().parameters()))     # 2433
```
   Bằng tay: (8×32 + 32) + (32×32 + 32) × 2 + (32×1 + 1) = 288 + 1056 × 2 + 33 = **2433**.
2. Kết quả mẫu (cùng seed 42): dừng ở epoch 161, tốt nhất epoch 141, **MAE test = 31,0 nghìn USD**, tốt hơn 33,3 của MSELoss. `L1Loss` tối ưu **trực tiếp** thước đo MAE, nên MAE giảm. Đổi lại, các sai số lớn có thể lớn hơn, vì L1 không phạt nặng sai số lớn như MSE (bài 2.3). Bài học: **chọn loss khớp với thước đo bạn quan tâm**. Lưu ý: khi đổi loss, giá trị `val_loss` in ra giờ chính là MAE, không còn là MSE.
3. Lỗi 1: **`nn.Softmax` ở lớp cuối**: `CrossEntropyLoss` đã tự làm softmax, nên softmax bị áp hai lần (mục 4.1). Bỏ `nn.Softmax(dim=1)`. Lỗi 2: **thiếu `optimizer.zero_grad()`**, gradient cộng dồn qua các batch (bài 3.8). Thêm `optimizer.zero_grad()` trước `loss.backward()`.
4. Code: `nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))` và `torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)`. Kết quả mẫu: dừng ở epoch 136, **MAE test = 32,5 nghìn USD**, chỉ tốt hơn 33,3 một chút (cỡ dao động khi đổi seed). Với 13.753 mẫu train và mạng chỉ 4.801 tham số, mô hình **không overfit nặng** (train loss và val loss khá gần nhau ở mục 8.2), nên regularization **không cải thiện nhiều**. Đây đúng là bài học của bảng chẩn đoán (bài 3.7, mục 9): regularization chữa **overfitting**, không chữa underfitting. Muốn cải thiện thật sự ở đây, hãy thử mạng lớn hơn, lr schedule, hoặc thêm đặc trưng như bài 2.16.
5. Code:
```python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
Xtr, Xtam, ytr, ytam = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
Xval, Xte, yval, yte = train_test_split(Xtam, ytam, test_size=0.5, random_state=42, stratify=ytam)
sc = StandardScaler().fit(Xtr)

class IrisDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(sc.transform(X), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)              # int64, shape (n,)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

co_dinh_seed(42)
train_loader = DataLoader(IrisDataset(Xtr, ytr), batch_size=16, shuffle=True)
test_loader = DataLoader(IrisDataset(Xte, yte), batch_size=64)
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))   # 3 logits, KHÔNG softmax
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(100):
    train_one_epoch(model, train_loader, loss_fn, optimizer, "cpu")

model.eval()
with torch.no_grad():
    dung = sum((model(Xb).argmax(dim=1) == yb).sum().item() for Xb, yb in test_loader)
print("Accuracy test:", dung / len(yte))
```
   Kết quả mẫu: **accuracy test 0,9** (27/30 mẫu đúng; mỗi mẫu sai là 3,3%). Đổi seed, con số có thể từ khoảng 0,9 đến 1,0. Hai loài Versicolor và Virginica có vài mẫu nằm chồng lên nhau, nên khó đạt tuyệt đối. Để ý `evaluate` ở mục 6.2 tính MAE nên không dùng được nguyên cho phân loại: hãy viết hàm `evaluate_acc` tương tự, dùng `argmax`.

---

## 15. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Hai cách định nghĩa mô hình trong PyTorch? | `nn.Sequential(...)` hoặc class kế thừa `nn.Module` với `__init__` và `forward`. |
| `nn.Linear(8, 64).weight` có shape gì? | (64, 8): (ra, vào); PyTorch tính X @ W.T + b. |
| Dataset cần hai phương thức nào? | `__len__` và `__getitem__`. |
| DataLoader làm gì? | Gom mẫu thành batch, xáo trộn mỗi epoch, có thể đọc song song. |
| Năm bước của một step huấn luyện? | forward → loss → zero_grad → backward → step. |
| `CrossEntropyLoss` cần đầu ra và nhãn dạng gì? | Logits (không softmax); nhãn int64 chỉ số lớp, shape (n,). |
| `model.eval()` khác `torch.no_grad()` thế nào? | eval đổi hành vi Dropout/BatchNorm; no_grad tắt ghi đồ thị. Đánh giá cần cả hai. |
| Checkpoint nên chứa gì? | state_dict mô hình + state_dict optimizer + epoch (+ chỉ số). |
| Kiểm tra nhanh code huấn luyện đúng hay sai? | Cho mô hình học thuộc 1 batch nhỏ: loss phải về gần 0. |
| Bàn giao mô hình cần đủ những gì? | Code kiến trúc + trọng số + tiền xử lý (scaler). |

**Bài tiếp theo:** 3.10 – Tổng quan CNN: vì sao ảnh cần một kiến trúc riêng.
