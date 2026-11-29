# Bài 3.13 – Project 2: Phân loại chữ số viết tay MNIST

> **Giai đoạn 3 · 3 buổi** · Dữ liệu và mốc so sánh → Huấn luyện và chọn mô hình → Đánh giá và bàn giao.

## Sau bài này bạn có thể

- Tạo tập train và validation từ MNIST, giữ riêng tập test và kiểm tra ảnh cùng phân bố nhãn.
- Dùng Logistic Regression làm mốc, rồi huấn luyện và so sánh bốn cấu hình MLP bằng PyTorch.
- Đọc ma trận nhầm lẫn, phân tích ảnh bị đoán sai và giải thích giới hạn của kết quả.
- Lưu, tải lại mô hình và viết hàm dự đoán cho một ảnh đúng định dạng.

## Ôn nhanh

- Bài 1.3 và 1.8 giải thích `argmax`, shape và phép nhân ma trận.
- Bài 1.11 và 2.5 hướng dẫn chia dữ liệu và đọc ma trận nhầm lẫn.
- Bài 3.2, 3.7 và 3.9 cung cấp MLP, Dropout, BatchNorm và vòng lặp PyTorch.
- Bài 3.10 cung cấp CNN cho phần mở rộng.

## Nhập vai nhận dự án

Một nhóm số hóa phiếu khảo sát muốn đọc các ô mã viết tay. Giả sử mỗi ô đã được cắt, căn giữa và chứa đúng một chữ số. Bạn cần trả về chữ số từ 0 đến 9 và cho nhóm biết những kiểu lỗi nào còn thường gặp. Dùng MNIST làm dữ liệu thực hành. Mục tiêu là **test accuracy từ 97% trở lên**, đo sau khi đã chọn mô hình trên validation.

Hãy hình dung mỗi ảnh là một tờ giấy kẻ 28 hàng và 28 cột. Logistic Regression cộng điểm từ từng ô để bỏ phiếu cho mỗi chữ số. MLP có thêm lớp ẩn, nên có thể kết hợp những dấu hiệu như nét cong ở trên và nét gập ở dưới. Khi trải ảnh thành 784 số, thứ tự pixel vẫn cố định, nhưng MLP không có cơ chế dùng chung một bộ dò nét ở nhiều vị trí như CNN.

## Các khái niệm dùng trong dự án

| Tên tiếng Anh | Nghĩa tiếng Việt | Ví dụ trong bài |
|---|---|---|
| Baseline | Mốc so sánh để biết mô hình mới cải thiện đến đâu | Logistic Regression dùng 784 pixel |
| Logit | Điểm thô của một lớp trước softmax | Điểm ở vị trí 7 lớn nhất thì dự đoán số 7 |
| Checkpoint | Tệp lưu trạng thái cần để tải lại mô hình | Trọng số tốt nhất theo validation cùng cấu hình mạng |
| Domain shift | Sự thay đổi phân bố giữa dữ liệu huấn luyện và dữ liệu sử dụng | Ảnh phiếu thật bị lệch tâm hoặc có bóng mờ |

**Tính tay.** Giả sử trong một bài toán thu nhỏ có ba lớp, điểm thô là `[0, 0, ln(2)]`. Sau khi lấy hàm mũ, ta được `[1, 1, 2]`. Chia mỗi giá trị cho tổng 4, ta có xác suất `[0,25; 0,25; 0,50]`. Với nhãn thật ở vị trí 2, cross-entropy là `−ln(0,50) ≈ 0,693`. Ở đây `ln` là logarit tự nhiên. Trong code, `CrossEntropyLoss` nhận điểm thô và chỉ số lớp thật. Khi chỉ cần chọn lớp, `argmax` trên điểm thô cho cùng kết quả với `argmax` sau softmax.

## Buổi 1 – Dữ liệu và mốc Logistic Regression

### Ô 1 – Thiết lập và chia tập

Chạy các ô theo thứ tự trong cùng một notebook Colab. Có thể dùng CPU. GPU giúp rút ngắn phần huấn luyện PyTorch. Lần tải MNIST đầu tiên cần kết nối Internet. MNIST có 60.000 ảnh huấn luyện và 10.000 ảnh test chính thức, mỗi ảnh xám có kích thước 28 × 28. [Tài liệu MNIST của torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

```python
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)

# ToTensor đổi pixel uint8 0–255 thành float32 0–1.
to_tensor = transforms.ToTensor()
dev_data = datasets.MNIST(
    "data", train=True, download=True, transform=to_tensor
)
train_idx, val_idx = train_test_split(
    list(range(len(dev_data))),
    test_size=0.1,
    random_state=SEED,
    stratify=dev_data.targets.tolist(),
)
train_data = Subset(dev_data, train_idx)
val_data = Subset(dev_data, val_idx)

image, label = train_data[0]
print(len(train_data), len(val_data))
print(tuple(image.shape), image.dtype)
```

```text
54000 6000
(1, 28, 28) torch.float32
```

Chỉ dùng train để học trọng số. Dùng validation để chọn cấu hình và epoch. Giữ tập test chính thức cho buổi 3. Chia có phân tầng để hai tập con giữ gần đúng tỉ lệ các lớp.

### Ô 2 – Xem ảnh và kiểm tra phân bố

```python
fig, axes = plt.subplots(2, 4, figsize=(8, 4))
for i, ax in enumerate(axes.flat):
    image, label = train_data[i]
    ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Nhãn thật: {label}")
    ax.axis("off")
plt.tight_layout()
plt.show()

for name, indices in [("train", train_idx), ("validation", val_idx)]:
    counts = torch.bincount(dev_data.targets[indices], minlength=10)
    print(name, dict(enumerate(counts.tolist())))
```

Đọc ảnh từ trái sang phải. Kiểm tra chữ sáng trên nền tối và nhãn có hợp lý. Từ bảng đếm, tìm lớp ít mẫu nhất trong mỗi tập và so sánh **tỉ lệ** của lớp đó giữa hai tập.

### Ô 3 – Huấn luyện mốc trên 784 pixel

```python
def flat_for_sklearn(dataset, indices):
    # Giữ cùng thang pixel với ToTensor.
    pixels = dataset.data[indices].flatten(1).float().div(255)
    return pixels.numpy(), dataset.targets[indices].numpy()

x_train, y_train = flat_for_sklearn(dev_data, train_idx)
x_val, y_val = flat_for_sklearn(dev_data, val_idx)
baseline = LogisticRegression(max_iter=500)
baseline.fit(x_train, y_train)
baseline_val = baseline.score(x_val, y_val)
print(f"Logistic Regression | validation accuracy = {baseline_val:.4f}")
del x_train, y_train, x_val, y_val
```

Bạn sẽ nhận được một điểm trong khoảng 0–1. Ví dụ, `0.9200` nghĩa là phân loại đúng khoảng 92% ảnh validation. Số này minh họa cách đọc dòng kết quả. Hãy dùng số đo trong lần chạy của bạn để so sánh.

## Buổi 2 – Huấn luyện MLP và chọn mô hình

### Ô 4 – Định nghĩa mạng

Với batch có `B` ảnh, đầu vào là `(B, 1, 28, 28)`. Qua `Flatten` thành `(B, 784)`, sau đó mạng trả về `(B, 10)`. Ví dụ, mạng 784 → 128 → 64 → 10 có `(784 + 1) × 128 + (128 + 1) × 64 + (64 + 1) × 10 = 109.386` tham số, với `+1` tính bias của mỗi nơ-ron.

```python
def build_model(config):
    layers = [nn.Flatten()]
    in_features = 784
    for width in config["hidden"]:
        layers.append(nn.Linear(in_features, width))
        if config["batch_norm"]:
            layers.append(nn.BatchNorm1d(width))
        layers.append(nn.ReLU())
        if config["dropout"]:
            layers.append(nn.Dropout(config["dropout"]))
        in_features = width
    layers.append(nn.Linear(in_features, 10))
    return nn.Sequential(*layers)

reference = dict(hidden=[128, 64], batch_norm=False, dropout=0.0)
preview = build_model(reference)
print(tuple(preview(torch.zeros(2, 1, 28, 28)).shape))
print(sum(p.numel() for p in preview.parameters()))
```

```text
(2, 10)
109386
```

### Ô 5 – Dùng lại vòng lặp huấn luyện của bài 3.9

```python
loss_fn = nn.CrossEntropyLoss()

def train_one_epoch(model, loader, optimizer):
    model.train()
    loss_sum = 0.0
    count = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * labels.numel()
        count += labels.numel()
    return loss_sum / count

@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    loss_sum = 0.0
    truths, predictions = [], []
    for images, labels in loader:
        logits = model(images.to(DEVICE))
        loss = loss_fn(logits, labels.to(DEVICE))
        loss_sum += loss.item() * labels.numel()
        truths.append(labels.cpu())
        predictions.append(logits.argmax(dim=1).cpu())
    truth, pred = torch.cat(truths), torch.cat(predictions)
    accuracy = (truth == pred).float().mean().item()
    return loss_sum / truth.numel(), accuracy, truth, pred
```

Ví dụ, nếu batch 3 ảnh có loss trung bình 0,2 và batch 1 ảnh có loss 0,8 thì loss của cả 4 ảnh là `(3 × 0,2 + 1 × 0,8) / 4 = 0,35`. Nhân với số ảnh trước khi cộng để batch cuối được tính đúng trọng số.

### Ô 6 – Chạy bốn thí nghiệm và ghi CSV

Giữ cùng tập dữ liệu, batch size 128 và ngân sách tối đa 12 epoch cho mỗi cấu hình. Cấu hình A là mốc MLP. B thay độ sâu và thêm Dropout, C thêm BatchNorm vào B, D thử SGD và một learning rate phù hợp cho SGD. Kết quả A–B và C–D phản ánh **tổ hợp** thay đổi. Muốn đo ảnh hưởng của riêng Dropout, hãy chạy thêm một cặp chỉ khác giá trị Dropout.

```python
configs = {
    "A": dict(
        hidden=[128], batch_norm=False, dropout=0.0,
        optimizer="adam", lr=0.001,
    ),
    "B": dict(
        hidden=[128, 64], batch_norm=False, dropout=0.20,
        optimizer="adam", lr=0.001,
    ),
    "C": dict(
        hidden=[128, 64], batch_norm=True, dropout=0.20,
        optimizer="adam", lr=0.001,
    ),
    "D": dict(
        hidden=[128, 64], batch_norm=True, dropout=0.20,
        optimizer="sgd", lr=0.05,
    ),
}

val_loader = DataLoader(val_data, batch_size=256)
best = None
rows = []

for name, cfg in configs.items():
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_data, batch_size=128, shuffle=True, generator=generator
    )
    model = build_model(cfg).to(DEVICE)
    if cfg["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=cfg["lr"], momentum=0.9
        )

    for epoch in range(1, 13):
        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        row = dict(
            run=name, epoch=epoch, hidden="-".join(map(str, cfg["hidden"])),
            dropout=cfg["dropout"], batch_norm=cfg["batch_norm"],
            optimizer=cfg["optimizer"], lr=cfg["lr"],
            train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
        )
        rows.append(row)

        # Ưu tiên accuracy cao hơn. Nếu bằng nhau, chọn loss thấp hơn.
        score = (val_acc, -val_loss)
        if best is None or score > best:
            best = score
            torch.save(
                dict(config=cfg, run=name, epoch=epoch, val_acc=val_acc,
                     model_state=model.state_dict()),
                OUT / "mnist_mlp.pt",
            )
    best_val = max(row["val_acc"] for row in rows if row["run"] == name)
    print(name, f"best val = {best_val:.4f}")

with (OUT / "mnist_experiments.csv").open(
    "w", encoding="utf-8", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
```

CSV có 48 dòng dữ liệu và một dòng tên cột. Điểm từng lần chạy có thể dao động theo thiết bị và phiên bản thư viện, kể cả khi dùng cùng seed.

### Ô 7 – Đọc đường học trước khi mở test

```python
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for name in configs:
    run = [row for row in rows if row["run"] == name]
    epochs = [row["epoch"] for row in run]
    axes[0].plot(epochs, [r["val_acc"] for r in run], label=name)
    axes[1].plot(epochs, [r["val_loss"] for r in run], label=name)
axes[0].axhline(baseline_val, linestyle="--", label="Logistic")
for ax, title in zip(axes, ["Validation accuracy", "Validation loss"]):
    ax.set(xlabel="Epoch", ylabel=title)
    ax.legend()
plt.tight_layout()
plt.show()
```

Lấy một dòng trong CSV để giải thích vì sao checkpoint đó được chọn. Nếu train loss vẫn giảm nhưng validation loss tăng liên tục, hãy xem khả năng mô hình đang quá khớp hoặc đoán ngày càng tự tin ở các mẫu sai.

## Buổi 3 – Đánh giá và bàn giao

### Ô 8 – Tải checkpoint và đánh giá trên test

Sau khi chốt cấu hình, đánh giá những mô hình đã định trước trên test và ghi kết quả vào báo cáo. Nếu chưa đạt 97%, ghi điểm thực tế. Dùng validation hoặc dữ liệu mới cho những vòng phát triển tiếp theo. Chỉ tải checkpoint do bạn tạo hoặc từ nguồn tin cậy.

```python
checkpoint = torch.load(
    OUT / "mnist_mlp.pt", map_location="cpu", weights_only=True
)
best_model = build_model(checkpoint["config"]).to(DEVICE)
best_model.load_state_dict(checkpoint["model_state"])
best_model.eval()

test_data = datasets.MNIST(
    "data", train=False, download=True, transform=to_tensor
)
test_loader = DataLoader(test_data, batch_size=256)
test_loss, test_acc, truth, pred = evaluate(best_model, test_loader)

x_test, y_test = flat_for_sklearn(test_data, slice(None))
baseline_test = baseline.score(x_test, y_test)
print(f"Logistic Regression | test accuracy = {baseline_test:.4f}")
print(f"MLP {checkpoint['run']} | epoch {checkpoint['epoch']}")
print(f"Test loss = {test_loss:.4f} | test accuracy = {test_acc:.4f}")
print(f"Đoán đúng {(truth == pred).sum().item()}/{len(truth)} ảnh")
```

Nếu đoán đúng 9.740 trên 10.000 ảnh thì accuracy là `9.740 / 10.000 = 97,40%`. Hãy lưu đồng thời số ảnh đúng, accuracy và cấu hình đang dùng.

### Ô 9 – Xem ma trận và ảnh bị đoán sai

```python
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

matrix = confusion_matrix(truth.numpy(), pred.numpy(), labels=range(10))
display = ConfusionMatrixDisplay(matrix, display_labels=list(range(10)))
_, ax = plt.subplots(figsize=(7, 6))
display.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
plt.tight_layout()
plt.show()

off_diagonal = torch.as_tensor(matrix).clone()
off_diagonal.fill_diagonal_(0)
if off_diagonal.max().item() > 0:
    flat_index = off_diagonal.argmax().item()
    actual, guessed = divmod(flat_index, 10)
    print(f"Nhầm nhiều nhất: thật {actual}, đoán {guessed}")

    wrong = ((truth == actual) & (pred == guessed)).nonzero().flatten()
    _, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, wrong[:8].tolist()):
        image, label = test_data[index]
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Thật {label}, đoán {pred[index].item()}")
    plt.tight_layout()
    plt.show()
```

Ô hàng 4, cột 9 đếm ảnh số **4** bị đoán thành **9**. Hãy nhìn ảnh trước khi viết giả thuyết. Chẳng hạn, bạn có thể thấy nét đầu của một số 4 khép thành vòng. Để so sánh lớp nào dễ bị nhầm hơn, chia từng hàng cho tổng của hàng đó rồi đọc tỉ lệ.

### Ô 10 – Viết giao diện dự đoán cho một ảnh

Hàm nhận ảnh PIL mode `L`, kích thước 28 × 28, chữ sáng trên nền tối và đã căn giữa. Ảnh chụp ô phiếu thật cần được đánh giá và tiền xử lý riêng. Giá trị softmax cao có thể đi kèm dự đoán sai.

```python
from PIL import Image

@torch.inference_mode()
def predict(image):
    if not isinstance(image, Image.Image):
        raise TypeError("Đầu vào phải là ảnh PIL.")
    if image.mode != "L" or image.size != (28, 28):
        raise ValueError("Cần ảnh xám mode L, kích thước 28 × 28.")
    x = to_tensor(image).unsqueeze(0).to(DEVICE)
    probabilities = best_model(x).softmax(dim=1)[0]
    digit = probabilities.argmax().item()
    return digit, probabilities[digit].item()

sample = Image.fromarray(test_data.data[0].numpy())
digit, score = predict(sample)
print(f"Đoán {digit} | điểm softmax {score:.3f}")
assert digit == pred[0].item()
```

### Gói bàn giao

Trong notebook, chạy lại từ đầu và lưu CSV thí nghiệm, checkpoint và kết quả đánh giá. Khi đưa vào portfolio, tách phần tải và chia dữ liệu sang `src/data.py`, kiến trúc sang `src/model.py`, vòng huấn luyện sang `src/train.py`. Giữ notebook để trình bày EDA và phân tích lỗi.

```text
mnist-project/
├── README.md
├── notebooks/
│   └── project_mnist.ipynb
├── src/
│   ├── data.py
│   ├── model.py
│   └── train.py
└── artifacts/
    ├── mnist_experiments.csv
    └── mnist_mlp.pt
```

README ghi bài toán, nguồn dữ liệu, môi trường, cách chạy theo thứ tự, seed và cách chia tập. Thêm bảng validation của bốn cấu hình, kết quả test của mô hình đã chốt, ảnh lỗi kèm nhận xét và hợp đồng đầu vào của `predict`. Nếu dùng `python -m src.train` trong README, hãy thử lệnh từ thư mục gốc trước khi công bố.

## Lỗi thường gặp

| Dấu hiệu | Cách kiểm tra và sửa |
|---|---|
| Loss giảm chậm dù shape đúng | Kiểm tra lớp cuối trả logits trực tiếp cho cross-entropy. |
| Kết quả dự đoán một ảnh không ổn định | Gọi `eval()` để Dropout và BatchNorm chuyển chế độ. |
| Dự đoán trên ảnh rời khác kết quả notebook | So sánh mode ảnh, thứ tự chiều, độ sáng, vị trí và phép chia 255. |
| Điểm test tăng sau mỗi lần chỉnh tham số | Kiểm tra quy trình. Chọn cấu hình và epoch trên validation. |
| Một lớp sai nhiều hơn các lớp khác | Xem tỉ lệ nhầm theo từng hàng và kiểm tra trực tiếp các ảnh. |

## Ứng dụng

- **Số hóa biểu mẫu:** phân loại từng ô sau khi phát hiện và cắt ô.
- **Hậu cần:** đọc chữ số trong mã viết tay trên nhãn nội bộ và chuyển trường hợp khó cho người kiểm tra.
- **Giáo dục:** nhận dạng chữ số trong bài tập tương tác và cho phép học sinh sửa kết quả.

## Tóm tắt

```text
Ảnh xám 28 × 28
  ├── Train → Logistic Regression và MLP
  ├── Validation → so sánh cấu hình, chốt checkpoint
  └── Test → accuracy, ma trận nhầm lẫn, xem ảnh sai
                                  ↓
                       checkpoint + predict + README
```

## Trắc nghiệm

1. **Nhớ/Hiểu.** Một ảnh MNIST trải phẳng có bao nhiêu phần tử? A. 28 · B. 784 · C. 10 · D. 1.024.
2. **Nhớ/Hiểu.** Đầu ra của MLP cho một batch 32 ảnh có shape nào? A. `(32, 784)` · B. `(10, 32)` · C. `(32, 10)` · D. `(32,)`.
3. **Nhớ/Hiểu.** Tập nào dùng để chọn epoch? A. Test · B. Validation · C. Ghép train với test · D. Ảnh sử dụng thực tế.
4. **Nhớ/Hiểu.** `CrossEntropyLoss` trong bài nhận gì? A. Logits và chỉ số nhãn · B. Lớp dự đoán và nhãn · C. Ảnh đầu vào và nhãn · D. Chỉ nhãn.
5. **Vận dụng.** `argmax` của `[0.2, 1.2, -0.1]` là gì? A. 0 · B. 2 · C. 1.2 · D. 1.
6. **Vận dụng.** Ô hàng 7, cột 1 bằng 15 nghĩa là gì? A. 15 ảnh số 1 bị đoán thành 7 · B. 15 ảnh số 7 bị đoán thành 1 · C. 15 ảnh số 7 đoán đúng · D. Có 15 lớp.
7. **Vận dụng.** Test có 10.000 ảnh và đoán sai 260 ảnh. Accuracy bằng bao nhiêu? A. 2,6% · B. 26% · C. 97,4% · D. 99,74%.
8. **Vận dụng.** Dự đoán bằng mạng có BatchNorm và Dropout. Cặp thao tác phù hợp là gì? A. `train()` và `backward()` · B. Chỉ `zero_grad()` · C. Chỉ `softmax()` · D. `eval()` và `inference_mode()`.
9. **Phân tích.** B khác A ở độ sâu và Dropout. B được điểm cao hơn. Kết luận nào hợp lý? A. Dropout tạo ra toàn bộ cải thiện · B. Tổ hợp B thắng trong lần thử, cần thử riêng từng yếu tố · C. Mạng sâu luôn thắng · D. Đổi sang chọn theo test.
10. **Phân tích.** MNIST đạt 98% nhưng phiếu thật sai nhiều. Việc phù hợp đầu tiên là gì? A. Kiểm tra dữ liệu đại diện, căn ảnh và phân bố lỗi · B. Tăng điểm softmax bằng tay · C. Dùng MNIST test chọn tham số · D. Coi 98% là điểm trên phiếu thật.

## Thực hành

### Bài 1 – Kiểm tra một mẫu

Chọn ảnh test ở chỉ số 7 sau khi hoàn tất dự án. In nhãn, chữ số dự đoán và điểm softmax. So sánh với kết quả đánh giá theo batch.

```python
k = 7
# TODO: Tạo ảnh PIL từ pixel gốc, gọi predict và so với pred[k].
```

### Bài 2 – Đo ảnh hưởng riêng của Dropout trên MNIST

Thêm một cấu hình có cùng kiến trúc, optimizer và learning rate như B, với Dropout bằng 0. So sánh điểm validation tốt nhất và đường loss. Làm thí nghiệm trong một bản sao notebook hoặc thư mục kết quả khác để giữ checkpoint đã bàn giao.

```python
# TODO: Tạo đối chứng từ B và thay một trường.
# TODO: Dùng vòng lặp buổi 2 để so sánh hai cấu hình trên validation.
```

### Bài 3 – Mở rộng dự án

Chọn một hướng và giải thích tiêu chí so sánh trước khi chạy.

- **CNN nhỏ:** thử hai lớp convolution, đặt mục tiêu test accuracy từ 98,5%, báo cáo số tham số và đối chiếu với MLP.
- **Fashion-MNIST:** giữ quy trình chia tập, so sánh khó khăn qua ma trận nhầm lẫn và ảnh sai của từng bộ.
- **Dữ liệu tín dụng bài 2.19:** so sánh MLP với LightGBM trên cùng cách chia và thước đo phù hợp với chi phí lỗi. Kết luận trong phạm vi dữ liệu và thí nghiệm.

```python
# TODO: Khai báo dữ liệu, mô hình và thước đo cho hướng đã chọn.
# TODO: Lưu kết quả validation, báo cáo test và phân tích lỗi.
```

Tự chấm bài mở rộng theo ba tiêu chí. So sánh dùng cùng điều kiện, kết quả có thể tái tạo từ README và phân tích có bằng chứng từ dữ liệu.

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vì sao 784 đặc trưng? | 28 hàng × 28 cột của ảnh một kênh. |
| Vì sao mốc Logistic Regression hữu ích? | Cho biết mô hình đơn giản làm được đến đâu với cùng dữ liệu. |
| Chọn checkpoint dựa trên tập nào? | Validation. Ưu tiên accuracy, dùng loss để phân định khi bằng nhau. |
| Khi nào gọi `eval()`? | Khi đánh giá hoặc dự đoán, để các lớp như Dropout và BatchNorm dùng chế độ đánh giá. |
| Vì sao xem từng ảnh sai sau khi đọc ma trận? | Ma trận chỉ ra cặp hay nhầm. Ảnh giúp đặt giả thuyết về kiểu nét, vị trí hoặc nhiễu. |

## Đọc thêm và chuyển sang nhánh chuyên sâu

Nếu dịch chữ số sang phải vài pixel, mô hình nào giữ được kết quả tốt hơn và bạn sẽ kiểm tra thế nào? Câu hỏi này dẫn sang xử lý ảnh ở **CV1.1**. Nếu mỗi mẫu là một đoạn chữ tiếng Việt, bạn cần biến đầu vào thành số như thế nào? Đó là điểm bắt đầu của **NLP1.1**.

## Đáp án và lời giải

### Trắc nghiệm

1. **B.** 28 × 28 = 784. A là kích thước một cạnh, C là số lớp, D là 32 × 32.
2. **C.** 32 hàng, mỗi hàng 10 logits. A là đầu vào đã trải, B đảo chiều, D là shape sau `argmax` theo chiều lớp.
3. **B.** Validation dành cho quyết định mô hình. A dùng để báo cáo cuối, C làm rò rỉ tập test, D thuộc đánh giá triển khai riêng.
4. **A.** Loss cần điểm từng lớp và nhãn thật. B đã mất thông tin điểm, C đưa ảnh thay cho logits, D thiếu đầu ra mô hình.
5. **D.** 1,2 lớn nhất và nằm ở vị trí 1. A, B là vị trí của hai điểm nhỏ hơn, C là giá trị.
6. **B.** Hàng là nhãn thật, cột là nhãn dự đoán. A đảo chiều, C nằm trên đường chéo, D nhầm số mẫu với số lớp.
7. **C.** `(10.000 − 260) / 10.000 × 100 = 97,4`. A là phần trăm sai, B và D sai phép đổi tỉ lệ.
8. **D.** `eval()` đổi chế độ lớp, `inference_mode()` tắt theo dõi gradient. A dùng cho huấn luyện. B và C không đổi chế độ lớp.
9. **B.** Hai yếu tố thay đổi đồng thời. A và C suy rộng quá mức, D làm sai vai trò của test.
10. **A.** Hãy đo trên phiếu đại diện và xem sai ở bước nào. B không cải thiện mô hình, C làm sai quy trình, D dùng kết quả của bộ dữ liệu khác.

### Thực hành

**Bài 1.** So sánh nhãn dự đoán ở hai chế độ chạy.

```python
k = 7
image = Image.fromarray(test_data.data[k].numpy())
digit, score = predict(image)
print(int(test_data.targets[k]), digit, round(score, 3))
assert digit == pred[k].item()
```

**Bài 2.** Trong bản sao notebook, dùng `configs = {"B": configs["B"], "B0": {**configs["B"], "dropout": 0.0}}` trước vòng lặp thí nghiệm. So sánh epoch tốt nhất của hai cấu hình trên validation. Nếu chênh lệch nhỏ, lặp lại với vài seed và báo cáo độ dao động.

**Bài 3.** Một phương án CNN là dùng hai lớp `Conv2d` với padding 1 và hai lớp pooling 2 × 2. Bản đồ đặc trưng từ 28 × 28 xuống 14 × 14 rồi 7 × 7. Với 32 kênh cuối, đặt lớp tuyến tính từ `32 * 7 * 7` sang 10 lớp. Dùng lại bộ khung huấn luyện và đếm tham số bằng `sum(p.numel() for p in model.parameters())`. Với hai hướng còn lại, đối chiếu theo cùng cách chia dữ liệu trong từng bài toán và ghi rõ giới hạn của phép so sánh.

