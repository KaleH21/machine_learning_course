# Bài CV2.5 – Transfer learning và fine-tuning

> **CV2 · 2 buổi** · Buổi 1 huấn luyện đầu phân loại. Buổi 2 mở chặng cuối, kiểm tra trọng số và so trên cùng validation.

## Sau bài này bạn có thể

- Nạp ResNet-18 với trọng số ImageNet và thay đúng đầu phân loại.
- Chuẩn bị dữ liệu theo số kênh, thang giá trị và chuẩn hóa đã xác định.
- Đóng băng tham số và kiểm soát trạng thái BatchNorm khi huấn luyện.
- Mở lại một chặng, lập optimizer mới với hai mức learning rate và đánh giá tác động.

## Ôn nhanh

2 buổi. Buổi 1 kiểm tra tiền xử lý, trọng số nguồn và BatchNorm khi huấn luyện head. Buổi 2 mở chặng cuối và so với học thêm cùng số epoch.

CV2.2 phân biệt thân và đầu. CV2.3 đã đọc các chặng ResNet-18. Bài 3.7 giải thích BatchNorm và bài 3.9 dùng optimizer và vòng đánh giá.

## Tình huống thực tế

Bạn có vài trăm ảnh nhãn và muốn dùng CNN. Huấn luyện cả mạng từ trọng số ngẫu nhiên có thể tốn dữ liệu. Một thân ResNet đã học từ ảnh tự nhiên cho ta điểm bắt đầu. Nếu ảnh mới rất khác ảnh cũ, cần đo xem đặc trưng có chuyển sang tốt hay không.

## Trực giác

Hãy hình dung người đã quen tìm cạnh, góc và kết cấu. Giai đoạn đầu, họ giữ cách quan sát và chỉ học tên nhóm mới. Giai đoạn sau, họ sửa một phần cách quan sát để nhận ra đặc điểm riêng của công việc mới. Sửa quá nhanh có thể làm mất kỹ năng đã có.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Pretrained weights | Trọng số đã huấn luyện trước | ResNet-18 học từ bài toán ImageNet trước khi nhận ảnh chữ số. |
| Transfer learning | Học chuyển giao | Dùng trọng số từ nhiệm vụ nguồn để bắt đầu nhiệm vụ đích. |
| Feature extraction | Trích đặc trưng cố định | Đóng băng thân và chỉ học Linear mới. |
| Fine-tuning | Tinh chỉnh | Mở layer4 và cập nhật chậm hơn đầu phân loại. |
| Domain gap | Khoảng cách miền dữ liệu | Nguồn là ảnh màu tự nhiên, đích là ảnh trắng đen 8 × 8. |

### Chuẩn bị đúng đầu vào, thay đúng đầu ra

Bản cài đặt ResNet-18 thông thường có `fc.in_features=512`. Đổi đầu 1.000 lớp thành 10 lớp bằng `nn.Linear(512, 10)`. Với bias, có `512×10+10=5.130` tham số head. Đầu mới cần học vì 10 vị trí bây giờ mang nghĩa chữ số 0–9.

Bộ biến đổi đi kèm weights cung cấp quy trình suy luận ImageNet chuẩn. Hãy đọc nó trước khi dùng. Trong thí nghiệm, ta chủ động tăng ảnh 8 × 8 lên 64 × 64 để giảm chi phí CPU, sao chép kênh xám thành ba kênh và giữ trung bình, độ lệch chuẩn theo weights. Việc tăng kích thước không tạo thêm nét thật. Chuẩn hóa theo `z=(p−μ)/σ`, với `p` là cường độ 0–1 của kênh, `μ,σ` là trung bình và độ lệch chuẩn tham chiếu. `z` không có đơn vị. Chẳng hạn `p=0,70, μ=0,50, σ=0,20` cho `z=1`. Dùng cùng tiền xử lý cho train và validation. [Trọng số và tiền xử lý Torchvision](https://docs.pytorch.org/vision/master/models.html)

### Hai loại trạng thái cần kiểm soát

`requires_grad_(False)` chặn gradient cho tham số đã đóng băng. Chỉ đưa tham số đang học vào optimizer. `eval()` đổi hành vi của những lớp như BatchNorm và Dropout. BatchNorm có tham số affine học được và bộ đệm trung bình/phương sai chạy. Nếu toàn mạng ở `train()`, các bộ đệm này vẫn có thể đổi dù tham số đóng băng. Trong bài, gọi `train()` rồi đặt riêng mọi BatchNorm về `eval()` để giữ bộ đệm. Khi mở layer4, affine của BatchNorm ở layer4 có thể học gradient dù các bộ đệm giữ nguyên. Khi đánh giá, dùng cả `model.eval()` và `torch.inference_mode()`. [Hướng dẫn transfer learning của PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

### Bắt đầu bằng head, rồi thử mở một phần thân

Mở layer4 sau khi có mốc validation của head. Khởi tạo optimizer mới để hai nhóm cùng được cập nhật. Ví dụ một bước SGD lý tưởng `w_mới = w − ηg` với `w` là trọng số, `η` là learning rate và `g` là gradient. Nếu `w=1,g=2`, với `η=0,01` ta có `0,98`. Với `η=0,001` ta có `0,998`. Ví dụ cho thấy tác động riêng của hệ số bước khi gradient giống nhau. Mã bài dùng AdamW nên bước thực có thêm trạng thái optimizer.

Kết quả sau tinh chỉnh có thể lên hoặc xuống. Đo trên cùng validation. Một lần chạy từ head sang fine-tuning thay cả phạm vi cập nhật lẫn số bước. Muốn tách riêng tác động mở thân, cần thêm đối chứng chỉ tiếp tục head cùng ngân sách.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các ô mẫu chạy trên CPU. Chạy lại từ đầu để đặt lại seed.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Chuẩn bị tập nhỏ và ảnh ba kênh

Ô đầu tiên. Lấy 320 train và 160 validation theo tỉ lệ nhãn, giữ hai tập rời. Dùng CPU và seed 25. Nguồn là ảnh Digits 8 × 8. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
import numpy as np
import torch
from copy import deepcopy
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(25)
torch.set_num_threads(2)
digits = load_digits()
train_idx, val_idx = train_test_split(
    np.arange(len(digits.target)), train_size=320, test_size=160,
    stratify=digits.target, random_state=25
)
weights = ResNet18_Weights.IMAGENET1K_V1
preset = weights.transforms()
mean = torch.tensor(preset.mean)[None, :, None, None]
std = torch.tensor(preset.std)[None, :, None, None]
labels = torch.tensor(digits.target, dtype=torch.long)

def prepare(ids):
    gray = torch.tensor(digits.images[ids], dtype=torch.float32)[:, None]
    resized = F.interpolate(gray / 16, (64, 64), mode="bilinear",
                            align_corners=False)
    rgb = resized.repeat(1, 3, 1, 1)
    return TensorDataset((rgb-mean)/std, labels[ids])

train = prepare(train_idx)
val = DataLoader(prepare(val_idx), batch_size=32)

def training_loader():
    return DataLoader(train, batch_size=32, shuffle=True,
                      generator=torch.Generator().manual_seed(25))

print(len(train), len(val.dataset), tuple(train[0][0].shape))
```

```text
320 160 (3, 64, 64)
```

### Ô 2 – Nạp weights, đóng băng và thay đầu

Sau Ô 1. Torchvision tải khoảng 45 MiB lần đầu và dùng cache ở lần sau. Giữ bản sao một tham số và một bộ đệm để xác minh.

```python
model = resnet18(weights=weights)
model.requires_grad_(False)
model.fc = nn.Linear(model.fc.in_features, 10)
initial_head = deepcopy(model.fc.state_dict())
old_conv = model.conv1.weight.detach().clone()
old_bn = model.bn1.running_mean.clone()

def trainable_count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

print("Tham số đang học:", trainable_count(model))
```

```text
Tham số đang học: 5130
```

### Ô 3 – Định nghĩa vòng cập nhật và vòng chấm

Sau Ô 1. Khi huấn luyện, khóa chế độ cập nhật bộ đệm BatchNorm. Cả hai hàm nhận model và loader, trả loss hoặc accuracy theo mẫu.

```python
def train_epoch(net, loader, optimizer):
    net.train()
    for layer in net.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = F.cross_entropy(net(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * yb.numel()
    return total / len(loader.dataset)

def accuracy(net, loader):
    net.eval()
    correct = 0
    with torch.inference_mode():
        for xb, yb in loader:
            correct += (net(xb).argmax(dim=1) == yb).sum().item()
    return correct / len(loader.dataset)
```

### Ô 4 – Huấn luyện riêng head

Sau Ô 2 và Ô 3. Huấn luyện hai epoch trên 320 ảnh và chấm trên 160 ảnh cố định. Điểm mẫu có thể dao động theo phiên bản.

```python
loader = training_loader()
head_opt = torch.optim.AdamW(model.fc.parameters(), lr=0.01)
for epoch in range(2):
    loss = train_epoch(model, loader, head_opt)
    print(f"Head {epoch+1}: loss={loss:.3f}, val={accuracy(model, val):.1%}")
assert torch.equal(old_conv, model.conv1.weight)
assert torch.equal(old_bn, model.bn1.running_mean)
print("Conv đầu và trung bình BatchNorm khớp bản đầu.")
```

```text
Head 1: loss=2.227, val=75.6%
Head 2: loss=0.695, val=81.2%
Conv đầu và trung bình BatchNorm khớp bản đầu.
```

### Ô 5 – Mở chặng cuối và kiểm tra thay đổi

Sau Ô 4. Giữ tham số các chặng đầu đóng băng. Dùng optimizer mới với tốc độ nhỏ hơn cho layer4. Điểm này thuộc cùng validation.

```python
model.layer4.requires_grad_(True)
last_conv = model.layer4[0].conv1.weight
last_before = last_conv.detach().clone()
fine_opt = torch.optim.AdamW([
    {"params": model.layer4.parameters(), "lr": 0.0003},
    {"params": model.fc.parameters(), "lr": 0.001}
])
print("Tham số đang học:", trainable_count(model))
loss = train_epoch(model, loader, fine_opt)
print(f"Tinh chỉnh: loss={loss:.3f}, val={accuracy(model, val):.1%}")
assert not torch.equal(last_before, last_conv)
assert torch.equal(old_conv, model.conv1.weight)
assert torch.equal(old_bn, model.bn1.running_mean)
```

```text
Tham số đang học: 8398858
Tinh chỉnh: loss=1.248, val=82.5%
```

### Ô 6 – Đối chiếu optimizer với danh sách tham số đang học

Sau Ô 5. So danh tính các tensor trong optimizer với tập tham số đang bật gradient. Kiểm tra sau khi mở layer4 và trước khi kết luận rằng lớp đã được tinh chỉnh.

```python
active = {id(p) for p in model.parameters() if p.requires_grad}
tracked = {id(p) for group in fine_opt.param_groups
           for p in group["params"]}
for group in fine_opt.param_groups:
    print(group["lr"], sum(p.numel() for p in group["params"]))
assert tracked == active
```

```text
0.0003 8393728
0.001 5130
```

**Tự kiểm tra.** Chỉ ra tại sao một lớp có thể có gradient mà không được cập nhật. Dùng đối chứng ở lời giải bài 3 để kiểm tra liệu việc mở lớp có tốt hơn học thêm một epoch với head.

## Phân tích kết quả và lỗi

Từ 5.130 tham số của head, số tham số được cập nhật tăng lên 8.398.858 khi mở chặng cuối. Các lệnh kiểm tra xác nhận một kernel layer4 thay đổi, trong khi kernel đầu mạng và bộ đệm trung bình BatchNorm được kiểm tra vẫn giữ nguyên. Đây là cách đối chiếu trực tiếp khi điểm validation thay đổi ít. Trong lần chạy mẫu, validation tăng từ 81,2% lên 82,5% sau khi mở layer4, nhưng đối chứng ở lời giải bài 3 đạt 88,1% khi chỉ huấn luyện thêm head. Nếu chỉ so trước và sau bước tinh chỉnh, ta sẽ bỏ qua tác động của việc học thêm một epoch.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Conv đầu báo cần ba kênh | In NCHW. Chuẩn bị đúng ba kênh và đúng thang giá trị. |
| Chỉ số lớp vượt số lớp | Kiểm tra head có 10 logits và nhãn nằm trong 0–9. |
| Layer4 có gradient mà trọng số giữ nguyên | Kiểm tra layer4 đã được thêm vào optimizer đang chạy. |
| Trọng số giữ nguyên nhưng đầu ra thân đổi | Kiểm tra BatchNorm running_mean và trạng thái train/eval. |
| Validation giảm sau tinh chỉnh | Giảm learning rate, giữ checkpoint validation tốt hơn và thử đối chứng cùng ngân sách. |

## Ứng dụng thực tế

- Phân loại ảnh hàng hóa tận dụng mô hình nguồn khi chỉ có ít ảnh nhãn mới.
- Đọc ảnh tài liệu có thể cần mở thêm tầng khi ảnh nguồn là ảnh tự nhiên.
- Nhận dạng loài cây dùng mốc cố định trước, rồi tinh chỉnh khi đủ dữ liệu cùng miền.

## Tóm tắt

1. Trọng số nguồn cung cấp điểm bắt đầu.
2. Chuẩn bị số kênh, thang số và chuẩn hóa trước khi thay head.
3. Đóng băng tham số và kiểm soát BatchNorm là hai việc riêng.
4. Mở chặng cuối cần optimizer biết tham số mới.
5. Đo trên cùng validation và theo dõi phần nào thật sự thay đổi.

```text
Ảnh đích → tiền xử lý → thân có weights → head mới
                                      ↘ mở một chặng → optimizer mới
                validation cố định → so loss, accuracy, trọng số
```

## Trắc nghiệm

### Nhớ và hiểu

1. Transfer learning bắt đầu từ gì? **A.** Trọng số từ nhiệm vụ nguồn · **B.** Nhãn ngẫu nhiên · **C.** Test làm train · **D.** Mỗi ảnh một mô hình
2. Đóng băng một tham số bằng gì? **A.** tensor.argmax · **B.** requires_grad_(False) · **C.** model.cuda · **D.** loss.item
3. Fine-tuning ở bài mở phần nào ngoài head? **A.** Tất cả dữ liệu test · **B.** Layer1 · **C.** Layer4 · **D.** Hàm loss
4. BatchNorm chạy có thể đổi gì ở chế độ train? **A.** Tên lớp · **B.** Số nhãn · **C.** Kích thước batch · **D.** Bộ đệm trung bình và phương sai

### Vận dụng

5. Linear(512,10) có bias có bao nhiêu tham số? **A.** 512 · **B.** 5.120 · **C.** 5.130 · **D.** 512.000
6. Với p=0,7, μ=0,5, σ=0,2, đầu ra chuẩn hóa gần bao nhiêu? **A.** 0,2 · **B.** 1 · **C.** 2,5 · **D.** 6
7. Optimizer cũ chỉ có head. Sau khi mở layer4, làm gì? **A.** Giữ nguyên optimizer luôn · **B.** Đưa tham số layer4 vào optimizer · **C.** Chỉ gọi eval · **D.** Thay nhãn thành one-hot
8. Dữ liệu đầu vào cho ResNet-18 trong bài có shape một ảnh nào? **A.** (64,64) · **B.** (64,64,3) · **C.** (3,64,64) · **D.** (1,8,8)

### Phân tích

9. Mọi tham số thân đã đóng băng mà BatchNorm running_mean đổi. Vì sao? **A.** BatchNorm vẫn ở chế độ train · **B.** Optimizer quên nhãn · **C.** Kích thước ảnh luôn sai · **D.** Inference mode tự cập nhật BN
10. Fine-tuning thêm một epoch đạt điểm cao hơn. Muốn cô lập tác động mở chặng, cần ca nào? **A.** Chỉ tiếp tục head cùng số bước · **B.** Tăng đồng thời kích thước và số lớp · **C.** Đổi tập validation · **D.** Thử lại với nhãn khác

## Bài tập thực hành

### Bài 1 · Kiểm tra optimizer và tham số học

Sau Ô 5. In hai mức learning rate và đếm tham số trong từng nhóm. Tổng phải bằng số tham số đang học.

```python
# TODO: Duyệt fine_opt.param_groups và đối chiếu trainable_count.
```

### Bài 2 · So thân ngẫu nhiên trên cùng Digits

Sau Ô 4. Dùng ResNet-18 khởi tạo ngẫu nhiên với đầu ban đầu giống Ô 2. Chỉ học đầu trong hai epoch. Báo validation và đối chiếu với pretrained head. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
# TODO: Tạo đối chứng ngẫu nhiên, giữ split, đầu và số epoch.
```

### Bài 3 · Đối chứng thêm một epoch head

Sau Ô 5. Xây lại mốc hai epoch head, sau đó cập nhật thêm một epoch chỉ head. So với fine-tuning ở cùng validation. Nộp bảng ba lần đo và nêu giới hạn khi optimizer có lịch khác.

```python
# TODO: Lặp mốc head, tạo đối chứng epoch 3 với ngân sách tương đương.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Bắt đầu chuyển giao từ đâu? | Trọng số đã học. |
| Head đổi theo gì? | Số nhãn đích. |
| requires_grad=False có khóa bộ đệm BatchNorm không? | Bộ đệm còn phụ thuộc chế độ train/eval. |
| Sau mở chặng cần kiểm tra gì? | Optimizer chứa tham số vừa mở. |
| So hai giai đoạn bằng tập nào? | Cùng một validation cố định. |

## Đọc thêm và chuẩn bị bài sau

CV2.6 tự xây một dự án phân loại từ chia ảnh tới đóng gói mô hình, rồi kiểm tra xem augmentation có ích trên tình huống nào.

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — A tái sử dụng kiến thức đã học. B phá nhãn, C rò rỉ, D không phải cơ chế chuyển giao.
2. **B** — B dừng tính gradient cho tham số. A chọn chỉ số, C đổi thiết bị, D lấy số loss.
3. **C** — Layer4 là chặng cuối được mở. A là dữ liệu, B giữ đóng băng, D không phải khối tham số ở bài.
4. **D** — D là thống kê chạy. A, B và C độc lập với việc cập nhật thống kê.
5. **C** — 512×10+10=5.130. A chỉ là số chiều vào, B thiếu bias, D nhầm số lớp.
6. **B** — (0,7−0,5)/0,2=1. A chỉ là hiệu, C và D dùng phép khác.
7. **B** — B cho optimizer cập nhật layer4. A thiếu tham số, C chỉ đổi chế độ, D không giải quyết cập nhật.
8. **C** — Mỗi ảnh có ba kênh trước hai trục không gian. A thiếu kênh, B đảo trục, D là ảnh trước xử lý.
9. **A** — Bộ đệm đổi khi dùng hành vi train. B và C không trực tiếp chi phối thống kê, D không tự chuyển trạng thái.
10. **A** — A giữ thêm cùng ngân sách nhưng vẫn đóng chặng. B, C và D làm so sánh thiếu kiểm soát.

### Bài 1 · Kiểm tra optimizer và tham số học

Mỗi nhóm có tập tham số riêng, tổng phải khớp.

```python
counts = []
for group in fine_opt.param_groups:
    n = sum(p.numel() for p in group["params"])
    counts.append(n)
    print(group["lr"], n)
assert sum(counts) == trainable_count(model)
```

### Bài 2 · So thân ngẫu nhiên trên cùng Digits

Dùng loader cùng seed để thứ tự batch trùng hai epoch head.

```python
torch.manual_seed(25)
control = resnet18(weights=None)
control.requires_grad_(False)
control.fc = nn.Linear(control.fc.in_features, 10)
control.fc.load_state_dict(initial_head)
control_loader = training_loader()
control_opt = torch.optim.AdamW(control.fc.parameters(), lr=0.01)
for _ in range(2):
    train_epoch(control, control_loader, control_opt)
print(f"Đối chứng ngẫu nhiên: {accuracy(control, val):.1%}")
```

### Bài 3 · Đối chứng thêm một epoch head

Khởi tạo lại optimizer ở epoch 3 với learning rate head 0,001 như Ô 5 để giữ đối chứng gần hơn.

```python
head_control = resnet18(weights=weights).requires_grad_(False)
head_control.fc = nn.Linear(head_control.fc.in_features, 10)
head_control.fc.load_state_dict(initial_head)
same_order = training_loader()
optim = torch.optim.AdamW(head_control.fc.parameters(), lr=0.01)
for _ in range(2):
    train_epoch(head_control, same_order, optim)
print(f"Mốc hai epoch: {accuracy(head_control, val):.1%}")
optim = torch.optim.AdamW(head_control.fc.parameters(), lr=0.001)
train_epoch(head_control, same_order, optim)
print(f"Thêm một epoch head: {accuracy(head_control, val):.1%}")
print(f"Tinh chỉnh: {accuracy(model, val):.1%}")
```
