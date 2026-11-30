# Bài CV2.10 – Thực nghiệm phân loại ảnh màu

## Sau bài này bạn có thể

- Đối chiếu CNN nhỏ và ResNet-18 học chuyển giao trên cùng tập ảnh RGB.
- Chọn checkpoint bằng macro-F1 trên validation rồi chấm test một lần.
- Báo số tham số, kích thước checkpoint và độ trễ suy luận CPU.

## Ôn nhanh

Ôn CNN ở CV2.1, đóng băng thân ở CV2.5, cách chốt split ở CV2.8 và macro-F1 ở CV2.9. Buổi 1 dựng dữ liệu và huấn luyện. Buổi 2 chấm, đo chi phí và giải thích đánh đổi.

## Tình huống chọn mô hình cho thiết bị nhỏ

Một ứng dụng ảnh cần phân loại bốn nhóm ảnh. Mô hình có trọng số học sẵn có thể tận dụng tốt dữ liệu ít, còn mô hình nhỏ dễ lưu và chạy trên thiết bị có tài nguyên hạn chế. Hãy đặt cả hai lên cùng một bảng đo trước khi chọn.

## Trực giác

Hai ứng viên làm cùng bộ câu hỏi, nhưng một người đã có kinh nghiệm từ trước. Bài so giúp ra quyết định trong điều kiện này. Để tách riêng lợi ích của kinh nghiệm, cần thêm một ứng viên cùng kiến trúc nhưng khởi tạo ngẫu nhiên.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| RGB (đỏ, lục, lam) | Ảnh có ba kênh màu. Batch PyTorch dùng thứ tự NCHW, ví dụ [32, 3, 64, 64]. |
| Frozen backbone (thân đóng băng) | Giữ các đặc trưng đã học và chỉ cập nhật đầu phân loại. |
| Checkpoint size (kích thước tệp lưu trọng số) | Số byte của tệp hoặc buffer lưu state_dict. Bộ đệm và định dạng tệp cũng chiếm chỗ. |
| Latency (độ trễ) | Thời gian hoàn thành một lượt dự đoán. Ví dụ 0,008 giây là 8 ms. |
| Median và P95 (trung vị và phân vị 95) | Hai mốc mô tả lượt điển hình và phía chậm của phân bố thời gian. |

### Hai cấu hình cùng điều kiện đích

Dùng bốn lớp từ CIFAR-10: máy bay, ô tô, chim và tàu. Lấy tập train và validation rời nhau từ phần train gốc. Tập test chỉ lấy từ phần test chính thức. Dùng cùng phép resize 64 × 64, cùng chuẩn hóa theo ResNet-18, cùng thứ tự batch và số epoch. Không áp augmentation để giữ phép so gọn. Kích thước 64 thấp hơn quy trình 224 × 224 thường dùng với ResNet-18 học sẵn. Kết luận giới hạn ở thiết lập này.

Hai lựa chọn là CNN nhỏ cập nhật toàn mạng, và ResNet-18 có pretrained weights chỉ cập nhật head. So hai giải pháp ứng dụng vì kiến trúc lẫn khởi tạo cùng thay đổi. Muốn kết luận riêng tác động của pretraining, so cùng ResNet-18 với và không có trọng số nguồn dưới cùng quy trình.

### Đo kích thước và thời gian

Một mô hình có `P` tham số float32 cần `4*P` byte cho tham số, vì mỗi số chiếm 4 byte. Ví dụ `P=250000` cần 1000000 byte, khoảng 0,95 MiB, với 1 MiB = 1048576 byte. Kích thước thực đo còn chứa bộ đệm và thông tin lưu trữ. Ghi riêng tổng, số tham số đang học và kích thước checkpoint.

Gọi `t0` và `t1` là hai mốc đồng hồ bằng giây. Độ trễ một lượt là `(t1-t0)*1000` ms. Nếu chênh 0,004 giây thì độ trễ 4 ms. Làm nóng trước khi đo, giữ cùng thiết bị, số luồng và batch size. Ví dụ năm lượt 2, 3, 4, 5 và 8 ms có trung vị 4 ms. P95 đọc phần lượt chậm và thường cần nhiều lượt để ổn định.

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Colab thường có sẵn torch và torchvision. Nếu thiếu, cài hai gói cùng lúc trong ô riêng.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Chọn tập train và validation có cùng số ảnh mỗi lớp

Notebook mới. Lần đầu cần mạng để tải CIFAR-10 và trọng số ResNet-18. Seed 30. Giữ test tới Ô 5. [Nguồn CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

Nếu máy chủ gốc tải chậm, có thể đặt bản lưu trữ `cifar-10-python.tar.gz` vào thư mục `cv2_cifar/` trước khi chạy. Torchvision kiểm tra mã băm của gói trước khi giải nén. [Bản lưu trữ CIFAR-10 dùng trong PaddlePaddle](https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz)

```python
import io
import platform
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T
from torchvision.models import ResNet18_Weights, resnet18

seed = 30
torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = ResNet18_Weights.IMAGENET1K_V1
spec = weights.transforms()
normalizer = T.Normalize(spec.mean, spec.std)
transform = T.Compose([T.Resize((64, 64)), T.ToTensor(), normalizer])
root = "cv2_cifar"
class_ids = (0, 1, 2, 8)
to_local = {label: i for i, label in enumerate(class_ids)}

def remap(label):
    return to_local[label]

def collect(base, per_class, random_seed):
    labels = np.asarray(base.targets)
    rng = np.random.default_rng(random_seed)
    return [rng.permutation(np.flatnonzero(labels == label))[:per_class]
            for label in class_ids]

source = datasets.CIFAR10(root, train=True, download=True,
                          transform=transform, target_transform=remap)
samples = collect(source, 160, seed)
train_ids = np.concatenate([group[:120] for group in samples]).tolist()
val_ids = np.concatenate([group[120:] for group in samples]).tolist()
assert not set(train_ids) & set(val_ids)
train = Subset(source, train_ids)
val = DataLoader(Subset(source, val_ids), batch_size=32)
names = [source.classes[i] for i in class_ids]
print(names, len(train), len(val.dataset), tuple(train[0][0].shape))
```

```text
['airplane', 'automobile', 'bird', 'ship'] 480 160 (3, 64, 64)
```

### Ô 2 – Dựng hai cấu hình

Sau Ô 1. CNN học mọi tham số. ResNet đóng băng thân và thay head bốn lớp. So số tham số đang học ngay lúc tạo.

```python
def small_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4),
    )

def transfer_cnn():
    model = resnet18(weights=weights).requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 4)
    return model

def make_pair():
    torch.manual_seed(seed)
    return {"CNN nhỏ": small_cnn(), "ResNet-18": transfer_cnn()}

models = make_pair()
for name, model in models.items():
    print(name, sum(p.numel() for p in model.parameters() if p.requires_grad))
```

```text
CNN nhỏ 23844
ResNet-18 2052
```

### Ô 3 – Định nghĩa cách chấm

Sau Ô 2. Hàm trả nhãn thật và nhãn đoán theo đúng thứ tự của loader. Macro-F1 là điểm chọn chính.

```python
@torch.inference_mode()
def predict(model, loader, run_device):
    model.eval()
    truth, guess = [], []
    for image, label in loader:
        guess.extend(model(image.to(run_device)).argmax(1).cpu().tolist())
        truth.extend(label.tolist())
    return np.asarray(truth), np.asarray(guess)

def macro_f1(truth, guess):
    return f1_score(truth, guess, labels=np.arange(4), average="macro",
                    zero_division=0)
```

### Ô 4 – Huấn luyện theo cùng ngân sách

Sau Ô 3. Mỗi cấu hình chạy 4 epoch, batch size 32. Khởi tạo shuffle cùng seed. Dùng AdamW với cùng learning rate. Khi bằng điểm, giữ epoch sớm hơn. In điểm từng epoch và giữ checkpoint tốt nhất trên validation.

```python
def fit_model(model):
    model = model.to(device)
    loader = DataLoader(train, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    selected = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(selected, lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    best_score = -1.0
    for epoch in range(1, 5):
        model.train()
        # Giữ bộ đệm BatchNorm của thân đã đóng băng.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        for image, label in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(image.to(device)), label.to(device))
            loss.backward()
            optimizer.step()
        score = macro_f1(*predict(model, val, device))
        print(epoch, f"val macro-F1 {score:.3f}")
        if score > best_score:
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            best_score = score
            best_epoch = epoch
    model.load_state_dict(best_state)
    return model.cpu().eval(), best_epoch, best_score

fitted = {}
for name, model in models.items():
    print(name)
    fitted[name] = fit_model(model)
```

### Ô 5 – Mở test và báo hiệu năng

Sau Ô 4. Lấy 40 ảnh mỗi lớp từ tập test chính thức, seed 31. Hai mô hình đã chốt cùng được chấm. Không dùng điểm này để đổi checkpoint.

```python
held = datasets.CIFAR10(root, train=False, download=False,
                        transform=transform, target_transform=remap)
test_ids = np.concatenate(collect(held, 40, seed + 1)).tolist()
test = DataLoader(Subset(held, test_ids), batch_size=32)
for name, (model, epoch, score) in fitted.items():
    truth, guess = predict(model, test, "cpu")
    print(name, "epoch", epoch, f"val F1 {score:.3f}",
          f"test F1 {macro_f1(truth, guess):.3f}",
          f"test accuracy {(truth == guess).mean():.1%}")
```

Kết quả mẫu trên Python 3.13, PyTorch 2.7.1 và torchvision 0.22.1. Các lần chạy có thể khác theo thiết bị và phiên bản.

```text
CNN nhỏ epoch 4 val F1 0.379 test F1 0.410 test accuracy 47.5%
ResNet-18 epoch 2 val F1 0.907 test F1 0.814 test accuracy 81.2%
```

### Ô 6 – Đo checkpoint và độ trễ CPU

Sau Ô 5. Dùng một ảnh đã chuẩn hóa, batch size 1 và cùng số luồng. Bỏ thời gian resize, tải tệp và hậu xử lý. Ghi CPU và phiên bản với số đo của bạn.

```python
@torch.inference_mode()
def latency(model, image, repeats=50):
    for _ in range(10):
        model(image)
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        model(image)
        durations.append((perf_counter() - start) * 1000)
    return np.percentile(durations, [50, 95])

example = train[0][0][None]
print(platform.platform(), platform.processor(), torch.__version__,
      "CPU threads", torch.get_num_threads())
for name, (model, _, _) in fitted.items():
    cache = io.BytesIO()
    torch.save(model.state_dict(), cache)
    size = cache.tell() / 2**20
    p50, p95 = latency(model, example)
    params = sum(p.numel() for p in model.parameters())
    print(name, params, f"{size:.2f} MiB",
          f"p50 {p50:.2f} ms, p95 {p95:.2f} ms")
```

Một lần đo với CPU Intel trên Windows, 2 luồng và batch 1.

```text
CNN nhỏ 23844 0.09 MiB p50 0.71 ms, p95 1.10 ms
ResNet-18 11178564 42.72 MiB p50 11.28 ms, p95 14.95 ms
```

Trong lần chạy này, ResNet-18 đạt macro-F1 cao hơn trên 160 ảnh test. Checkpoint của nó lớn hơn và p95 cao hơn trên CPU đã đo. Chỉ 2.052 tham số của head được học, nhưng toàn bộ thân vẫn cần lưu và chạy khi suy luận. Hãy dùng cùng lúc điểm test, kích thước và độ trễ để xác định mô hình phù hợp với yêu cầu của thiết bị.

## Phân tích lỗi

- **Nhãn 8 làm loss báo vượt phạm vi bốn lớp.** Kiểm tra ánh xạ mã CIFAR sang 0–3 ở mọi tập.
- **Cấu hình chọn train được chấm trên ảnh ngẫu nhiên tăng cường.** Đảm bảo validation dùng tiền xử lý cố định.
- **Đo nhầm thời gian đọc ảnh với tốc độ mô hình.** Dùng cùng tensor, làm nóng và ghi rõ phần đã đo.
- **Điểm trên bốn lớp được đọc như điểm toàn bộ CIFAR-10.** Ghi tên lớp, số ảnh và xuất xứ split trong báo cáo.

## Ứng dụng thực tế

- Phân loại ảnh sản phẩm trên máy bán hàng với giới hạn lưu trữ.
- Phân luồng ảnh kiểm định trên CPU ở xưởng.
- Chọn mô hình gợi ý nhãn ảnh màu khi dữ liệu gán nhãn ít.

## Tóm tắt

- Giữ chung split, tiền xử lý và ngân sách học trên dữ liệu đích.
- Chọn checkpoint bằng validation rồi mới mở test.
- Đọc chất lượng cùng kích thước tệp và độ trễ ở cùng điều kiện.

```text
Ảnh RGB → split cố định → CNN nhỏ và ResNet → chọn val → test và đo CPU
```

## Trắc nghiệm

1. (Hiểu) CIFAR-10 dùng bao nhiêu kênh màu? A. 1 · B. 2 · C. 3 · D. 10.
2. (Hiểu) Chọn checkpoint bằng tập nào? A. Train · B. Validation · C. Test · D. Ảnh đo tốc độ.
3. (Hiểu) Trong thử nghiệm, ResNet cập nhật phần nào? A. Toàn thân · B. Tất cả BatchNorm · C. Ảnh đầu vào · D. Head.
4. (Hiểu) P95 mô tả gì? A. Phía chậm của độ trễ · B. Số byte mỗi trọng số · C. Số lớp test · D. Tỉ lệ ảnh RGB.
5. (Vận dụng) 4 lớp, mỗi lớp 40 ảnh test. Có bao nhiêu ảnh? A. 40 · B. 80 · C. 120 · D. 160.
6. (Vận dụng) 250000 tham số float32 cần bao nhiêu byte chỉ cho tham số? A. 250000 · B. 1000000 · C. 500000 · D. 4000.
7. (Vận dụng) Một lượt tốn 0,006 giây. Độ trễ là bao nhiêu? A. 60 ms · B. 0,006 ms · C. 6 ms · D. 600 ms.
8. (Vận dụng) CIFAR gốc có nhãn 8 cho ship, head có 4 ô. Nên làm gì? A. Ánh xạ về chỉ số trong 0–3 · B. Để nguyên 8 · C. Gộp nhãn 8 vào chim · D. Chuyển sang ảnh xám.
9. (Phân tích) ResNet đạt F1 cao hơn trong thí nghiệm. Kết luận nào phù hợp? A. Mọi lợi ích do pretraining · B. ResNet luôn tốt hơn · C. Độ trễ luôn thấp hơn · D. Cấu hình ResNet đo tốt hơn trong thiết lập đã chạy.
10. (Phân tích) Đo hai mô hình ở batch 1 và batch 64 rồi so ms trực tiếp. Cần sửa gì? A. Chỉ tăng số lớp · B. Đo lại cùng batch và thiết bị · C. Bỏ validation · D. Đổi nhãn theo dự đoán.

## Bài tập thực hành

### Cơ bản

Sau Ô 6, tính dung lượng lý thuyết chỉ cho tham số và đối chiếu với MiB lưu bằng state_dict.

```python
# TODO: Nhân số phần tử với element_size rồi đổi sang MiB.
```

### Trung bình

Dùng tập validation của CIFAR-10. Mở tối đa ba lỗi của mô hình đã chọn và ghi đúng tên lớp. [Nguồn CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

```python
# TODO: Tìm lỗi trên val rồi đổi chuẩn hóa để vẽ ảnh gốc.
```

### Thử thách

Giữ hai checkpoint cố định, thử ảnh 48 × 48 và 64 × 64 trên cùng validation. Báo macro-F1, p50, p95 và lý do chọn theo một giới hạn chi phí tự nêu.

```python
# TODO: Dùng cùng ID validation, đổi kích thước và đo lại.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Giữ chung dữ liệu nào khi so hai mô hình? | Train, validation và test. |
| Test cho biết gì ở đây? | Kết quả cuối trên bốn lớp đã chốt. |
| Thân đóng băng nghĩa là gì? | Trọng số thân giữ cố định. |
| P50 là gì? | Trung vị các lần đo. |
| Tệp lớn hơn tổng byte tham số vì sao? | Có bộ đệm và thông tin lưu trữ. |

## Đọc thêm và chuẩn bị bài sau

CV3.1 mở rộng từ một nhãn toàn ảnh sang nhãn có vị trí. Với hai vật ở hai góc ảnh, cần thêm đầu ra gì để phân biệt vị trí? [ResNet-18 trong torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## Đáp án và lời giải

1. **C.** RGB có ba kênh. A là ảnh xám, B thiếu kênh, D là số lớp gốc.
2. **B.** Validation dùng chọn. A tối ưu trọng số, C báo cuối, D dùng đo thời gian.
3. **D.** Head được bật gradient. A và B bị đóng băng, C là dữ liệu.
4. **A.** Đây là phân vị của mẫu thời gian. B, C và D thuộc đại lượng khác.
5. **D.** 4 nhân 40. A, B và C chỉ đếm một phần.
6. **B.** Mỗi số chiếm 4 byte. A tính như một byte, C như hai byte, D sai quy mô.
7. **C.** Nhân 1000. A và D nhân quá mức, B chưa đổi đơn vị.
8. **A.** Mỗi lớp giữ một chỉ số mới hợp lệ. B vượt giới hạn, C đổi mục tiêu, D không sửa nhãn.
9. **D.** Thí nghiệm so hai cấu hình đầy đủ. A bỏ qua kiến trúc, B tổng quát quá xa, C cần số đo thời gian.
10. **B.** Thời gian phụ thuộc điều kiện đo. A, C và D không làm phép so công bằng.

### Lời giải thực hành

Sau Ô 6, in kích thước lý thuyết. Bộ nhớ khi chạy còn có tensor trung gian. Số MiB này chỉ đếm tham số.

```python
for name, (model, _, _) in fitted.items():
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    print(name, round(size / 2**20, 2), "MiB")
```

Với ảnh sai ở validation, đảo chuẩn hóa trước khi hiển thị. Chọn theo điểm validation đã có.

```python
chosen = max(fitted, key=lambda name: fitted[name][2])
model = fitted[chosen][0]
truth, guess = predict(model, val, "cpu")
mean = torch.tensor(spec.mean)[:, None, None]
std = torch.tensor(spec.std)[:, None, None]
for i in np.flatnonzero(truth != guess)[:3]:
    image, _ = val.dataset[i]
    rgb = (image * std + mean).clamp(0, 1).permute(1, 2, 0)
    plt.figure()
    plt.imshow(rgb)
    plt.title(f"Thật {names[truth[i]]}, đoán {names[guess[i]]}")
    plt.axis("off")
    plt.show()
```

Một cách làm là tạo hai loader dùng chung ID. Dưới giới hạn giả định p95 không quá 15 ms, chọn trong các cấu hình đạt giới hạn theo macro-F1 cao hơn. Nếu máy không có cấu hình đạt mốc, báo rõ kết quả.

```python
for side in (48, 64):
    prep = T.Compose([T.Resize((side, side)), T.ToTensor(), normalizer])
    alternate = datasets.CIFAR10(root, train=True, download=False,
                                 transform=prep, target_transform=remap)
    alternate_val = DataLoader(Subset(alternate, val_ids), batch_size=32)
    sample = alternate[train_ids[0]][0][None]
    for name, (model, _, _) in fitted.items():
        score = macro_f1(*predict(model, alternate_val, "cpu"))
        p50, p95 = latency(model, sample)
        print(side, name, f"{score:.3f}", f"{p50:.2f}", f"{p95:.2f}")
```
