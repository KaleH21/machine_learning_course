# Bài CV2.6 – Project CV-2: Phân loại ảnh chữ số bằng CNN

> **CV2 · 3 buổi** · Từ dữ liệu, thí nghiệm đối chứng đến mô hình có thể nạp lại.

## Sau bài này bạn có thể

- Xác định đầu vào, đầu ra và thước đo cho một bài toán phân loại ảnh.
- Chia Digits thành ba tập rời, huấn luyện hai CNN với điều kiện so sánh chung.
- Chọn cấu hình và checkpoint theo validation, đo trên test rồi phân tích lớp hay nhầm.
- Lưu weights và thông tin tiền xử lý để suy luận lại từ một ảnh 8 × 8.

## Ôn nhanh

3 buổi. Buổi 1 chốt split và baseline. Buổi 2 chọn mô hình theo validation. Buổi 3 đọc lỗi test, lưu và nạp lại mô hình.

CV2.1–CV2.3 đã đọc shape CNN. CV2.4 tách augmentation khỏi validation. CV2.5 so hai cách huấn luyện. Bài 2.5 đã dùng accuracy và ma trận nhầm lẫn. Bài 3.9 đã triển khai vòng huấn luyện PyTorch.

## Đề bài và trực giác

Một bộ đọc mã kiện cần gán một nhãn từ 0 đến 9 cho ảnh chứa đúng một chữ số. Các ô chữ có thể lệch nhẹ sang phải. Đầu vào project là ảnh xám 8 × 8 với giá trị 0–16 từ Digits. Đầu ra là một nhãn. Hệ thống khác sẽ cần cắt từng chữ ra trước nếu ảnh chứa nhiều chữ.

Bạn có hai bộ đọc với cùng kiến trúc. Một bộ tập trên ảnh gốc. Bộ kia gặp thêm ảnh dịch và xoay nhẹ. Cho cả hai làm cùng đề bình thường và cùng đề lệch để biết mỗi cách học có lợi trong tình huống nào.

## Thiết kế và cách chấm

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Baseline | Mốc đối chứng | CNN cùng kiến trúc, chỉ dùng tiền xử lý cố định. |
| Stratified split | Chia giữ tỉ lệ lớp | Cả ba tập đều có đủ các chữ số 0–9. |
| Stress test | Kiểm tra điều kiện khó | Dịch một pixel phải ở ảnh 16 × 16 bằng phép cố định. |
| Checkpoint | Trạng thái mô hình đã lưu | Bản weights của epoch đạt điểm validation cao nhất. |
| Confusion matrix | Ma trận nhầm lẫn | Ô hàng 8, cột 3 đếm ảnh số 8 bị dự đoán thành 3. |

### Chốt tiêu chí trước khi học

Dự án dùng Digits thay cho MNIST để có thể làm trọn vòng lặp trên CPU. Dữ liệu cung cấp nhãn số, nên ta so dự đoán với nhãn gốc. Dùng split theo ảnh có phân tầng vì ví dụ chỉ dùng ảnh và nhãn từ tập đóng gói. Kết quả đo mức tổng quát theo ảnh trong tập này. Nếu có mã người viết hoặc phiên thu ảnh, chia theo mã nhóm để đo tổng quát ngoài nguồn. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

Hai cấu hình có cùng CNN, trọng số khởi tạo, thứ tự batch và ngân sách 8 epoch. Giữ cả validation gốc và bản dịch phải cố định để chọn theo mục tiêu hỗn hợp hai điều kiện. Accuracy `a = m/N`, với `m` là số dự đoán khớp và `N` số ảnh. Nếu đúng 18 trong 20 ảnh thì `a=0,9=90%`. Điểm chọn checkpoint là `(a_sạch + a_lệch)/2`. Nếu đạt 90% và 80% thì điểm là 85%. Hai số thành phần vẫn cần được báo riêng. Mô hình có điểm bằng nhau giữ epoch sớm hoặc cấu hình đứng trước.

Test được dùng sau khi chốt cấu hình theo validation. Hai bản test gốc và dịch là hai điều kiện trên cùng nhóm ảnh. Ghi riêng từng điểm để đọc ảnh hưởng biến đổi. Bản dịch chỉ là mô phỏng một loại lệch, chưa đo được chất lượng trên camera thật.

### Kiến trúc và đầu ra

Ảnh `(N,1,16,16)` qua Conv, ReLU và MaxPool thành `(N,16,8,8)`. Khối thứ hai tăng kênh lên 32 rồi gộp về 2 × 2. Mỗi ảnh có `32×2×2=128` đặc trưng, đưa vào Linear để lấy 10 logits. Train dùng CrossEntropyLoss, suy luận lấy chỉ số lớn nhất rồi tra danh sách nhãn đã lưu.

## Phần 1 – Dữ liệu và mô hình đối chứng

Thực hiện một phần mỗi buổi trong cùng notebook. Các ô chính dùng CPU. Dùng seed 26 để chia dữ liệu và tái tạo điều kiện so sánh. Điểm mẫu có thể thay đổi khi đổi phiên bản hoặc thiết bị.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Nạp Digits và chốt split

Ô đầu tiên. Hai lần chia theo nhãn cho gần 60/20/20. Kiểm tra chỉ số rời nhau. Chưa dùng ảnh test để chọn cấu hình.

```python
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

seed = 26
torch.manual_seed(seed)
torch.set_num_threads(2)
data = load_digits()
ids = np.arange(len(data.target))
train_ids, held_ids = train_test_split(
    ids, test_size=0.4, stratify=data.target, random_state=seed
)
val_ids, test_ids = train_test_split(
    held_ids, test_size=0.5, stratify=data.target[held_ids], random_state=seed
)
assert not np.intersect1d(train_ids, val_ids).size
assert not np.intersect1d(train_ids, test_ids).size
assert not np.intersect1d(val_ids, test_ids).size
print("Train, validation, test:", len(train_ids), len(val_ids), len(test_ids))
```

```text
Train, validation, test: 1078 359 360
```

### Ô 2 – Định nghĩa tiền xử lý và hai điều kiện ảnh

Sau Ô 1. Giữ mọi đầu vào CNN ở 16 × 16. Pipeline train có thể thêm affine nhẹ. Bản kiểm tra lệch là dịch đúng một pixel sang phải, không rút ngẫu nhiên.

```python
input_size = 16
pixel_max = 16.0

def preprocess(batch, size, denominator):
    gray = batch.to(torch.float32)[:, None] / denominator
    return F.interpolate(gray, (size, size), mode="bilinear",
                         align_corners=False)

raw = torch.tensor(data.images)
inputs = preprocess(raw, input_size, pixel_max)
targets = torch.tensor(data.target, dtype=torch.long)

def shift_right(image):
    return TF.affine(image, angle=0, translate=[1, 0], scale=1,
                     shear=[0, 0], fill=0)

augment = T.RandomAffine(
    degrees=8, translate=(0.0625, 0.0625), fill=0,
    interpolation=T.InterpolationMode.BILINEAR
)

class DigitsSet(Dataset):
    def __init__(self, indices, transform=None):
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        image = inputs[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, targets[index]

val_clean = DataLoader(DigitsSet(val_ids), batch_size=64)
val_shift = DataLoader(DigitsSet(val_ids, shift_right), batch_size=64)
majority = targets[train_ids].bincount().argmax()
majority_acc = (targets[val_ids] == majority).float().mean().item()
print(f"Mốc lớp phổ biến trên val: {majority_acc:.1%}")
```

```text
Mốc lớp phổ biến trên val: 10.0%
```

### Ô 3 – Dựng CNN và kiểm tra logits

Sau Ô 2. Đầu vào thử có hai ảnh. Kiểm tra 10 điểm mỗi ảnh trước khi huấn luyện.

```python
def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, 10)
    )

starter = make_cnn()
start_state = deepcopy(starter.state_dict())
with torch.inference_mode():
    print("Logits:", tuple(starter(inputs[train_ids[:2]]).shape))
```

```text
Logits: (2, 10)
```

## Phần 2 – Huấn luyện và chọn theo validation

### Ô 4 – Định nghĩa cách chấm cố định

Sau Ô 2. Hàm infer trả nhãn thật và nhãn dự đoán theo thứ tự loader. Giữ loader validation và test không xáo trộn để xem được ảnh tương ứng.

```python
def infer(model, loader):
    model.eval()
    actual, guessed = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            actual.append(yb)
            guessed.append(model(xb).argmax(dim=1))
    return torch.cat(actual), torch.cat(guessed)

def fraction_correct(actual, guessed):
    return (actual == guessed).float().mean().item()

def measure(model, loader):
    return fraction_correct(*infer(model, loader))
```

### Ô 5 – Huấn luyện hai cấu hình và chọn checkpoint

Sau Ô 3 và Ô 4. Cả hai lượt lấy cùng trọng số khởi tạo. Generator riêng của DataLoader giữ thứ tự xáo trộn độc lập với phép augmentation.

```python
def fit(transform):
    torch.manual_seed(seed)
    model = make_cnn()
    model.load_state_dict(start_state)
    loader = DataLoader(
        DigitsSet(train_ids, transform), batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = None
    for epoch in range(1, 9):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        clean, shifted = measure(model, val_clean), measure(model, val_shift)
        score = (clean + shifted) / 2
        if best is None or score > best["score"]:
            best = dict(epoch=epoch, score=score, clean=clean, shifted=shifted,
                        state=deepcopy(model.state_dict()))
    return best

results = {"Gốc": fit(None), "Tăng cường": fit(augment)}
for name, row in results.items():
    print(f"{name}: epoch={row['epoch']}, sạch={row['clean']:.1%}, "
          f"lệch={row['shifted']:.1%}, điểm={row['score']:.1%}")
chosen = max(results, key=lambda name: results[name]["score"])
print("Đã chọn:", chosen)
```

```text
Gốc: epoch=8, sạch=81.6%, lệch=71.9%, điểm=76.7%
Tăng cường: epoch=7, sạch=82.2%, lệch=78.8%, điểm=80.5%
Đã chọn: Tăng cường
```

## Phần 3 – Chấm test, phân tích lỗi và lưu mô hình

### Ô 6 – Mở test sau khi chốt và đọc ma trận lỗi

Sau Ô 5. Báo hai điều kiện của mô hình đã chọn. Ma trận dùng điều kiện gốc. Trục dọc là nhãn thật, trục ngang là dự đoán.

```python
winner = make_cnn()
winner.load_state_dict(results[chosen]["state"])
test_clean = DataLoader(DigitsSet(test_ids), batch_size=64)
test_shift = DataLoader(DigitsSet(test_ids, shift_right), batch_size=64)
actual, predicted = infer(winner, test_clean)
cm = confusion_matrix(actual.numpy(), predicted.numpy(), labels=list(range(10)))
assert cm.sum() == len(test_ids)
print(f"Test gốc: {fraction_correct(actual, predicted):.1%}")
print(f"Test lệch: {measure(winner, test_shift):.1%}")
plt.imshow(cm, cmap="Blues")
plt.colorbar(label="Số ảnh")
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel("Dự đoán")
plt.ylabel("Nhãn thật")
plt.tight_layout()
plt.show()
```

```text
Test gốc: 80.6%
Test lệch: 76.9%
```

### Ô 7 – Lưu, nạp lại và thử suy luận một ảnh

Sau Ô 6. Tệp cv2_digits_checkpoint.pt do chính ô này tạo và có thể ghi lại khi chạy lại. Notebook cần định nghĩa make_cnn và preprocess để nạp.

```python
path = Path("cv2_digits_checkpoint.pt")
torch.save({
    "state": winner.state_dict(), "classes": list(range(10)),
    "input_size": input_size, "pixel_max": pixel_max
}, path)
bundle = torch.load(path, weights_only=True, map_location="cpu")
restored = make_cnn().eval()
restored.load_state_dict(bundle["state"])

def predict_digit(image):
    raw_image = torch.as_tensor(image, dtype=torch.float32)
    if raw_image.shape != (8, 8):
        raise ValueError("Cần một ảnh xám 8 × 8.")
    if not torch.isfinite(raw_image).all() or (raw_image < 0).any():
        raise ValueError("Giá trị ảnh cần hữu hạn và không âm.")
    if (raw_image > bundle["pixel_max"]).any():
        raise ValueError("Giá trị vượt thang Digits 0–16.")
    x = preprocess(raw_image[None], bundle["input_size"], bundle["pixel_max"])
    with torch.inference_mode():
        index = restored(x).argmax(dim=1).item()
    return bundle["classes"][index]

index = test_ids[0]
digit = predict_digit(raw[index])
assert digit == predicted[0].item()
print("Nhãn thật và nhãn nạp lại:", targets[index].item(), digit)
```

```text
Nhãn thật và nhãn nạp lại: 4 6
```

### Ô 8 – So recall theo lớp trên hai điều kiện đã chốt

Sau Ô 7. Dùng cùng checkpoint và cùng ID test. Ảnh dịch là một phiên bản của chính ảnh test sạch. In số mẫu của từng lớp cùng recall để thấy lớp nào giảm nhiều.

```python
shift_actual, shift_pred = infer(winner, test_shift)
assert torch.equal(actual, shift_actual)
for label in range(10):
    has_label = actual == label
    count = int(has_label.sum())
    clean_recall = (predicted[has_label] == label).float().mean()
    shift_recall = (shift_pred[has_label] == label).float().mean()
    print(label, count, f"{clean_recall:.1%}", f"{shift_recall:.1%}")
```

Mỗi dòng có mã lớp, số mẫu, recall ảnh sạch và recall ảnh dịch theo đúng thứ tự. Giá trị phụ thuộc checkpoint đã chọn.

```text
5 37 75.7% 43.2%
7 36 94.4% 94.4%
8 35 68.6% 40.0%
```

**Tự kiểm tra.** Chọn một lớp giảm nhiều để mở vài cặp ảnh ở cùng ID. Ghi điều kiện gây lỗi vào báo cáo và giữ checkpoint đã chốt.

## Phân tích kết quả, lỗi và yêu cầu nộp

Ở lần chạy mẫu, CNN có tăng cường tăng điểm validation lệch từ 71,9% lên 78,8% so với CNN gốc. Cả hai mốc được chọn theo trung bình hai điều kiện. Trên test, mô hình được chọn vẫn giảm từ 80,6% xuống 76,9% khi ảnh dịch sang phải. Dùng ma trận và cặp ảnh để xem còn sai ở đâu. Ví dụ ảnh đầu có nhãn 4 nhưng dự đoán 6, và sau nạp lại bộ đọc vẫn trả 6. Phép kiểm tra nạp lại xác nhận tính nhất quán của suy luận. Độ đúng vẫn cần đối chiếu với nhãn chuẩn.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Train cao, validation gốc thấp | Kiểm tra split, overfitting và khả năng augmentation phá nhãn. |
| Validation gốc tốt, bản lệch giảm mạnh | Mở cặp ảnh và xem nét mép bị mất hoặc mô hình nhạy vị trí. |
| Sai nhãn dù nạp cùng weights | Đối chiếu thang 0–16, nội suy, số kênh và ánh xạ chỉ số lớp. |
| Loss chạy nhưng đoán gần một lớp | So với mốc lớp phổ biến, kiểm tra tần suất nhãn và thứ tự logits. |
| Thử nhiều lần theo điểm test | Dùng validation cho mọi lần thử. Giữ một tập đánh giá mới nếu test cũ đã tác động lựa chọn. |

Nộp notebook chạy từ đầu, bảng validation của hai cấu hình, kết quả test của cấu hình đã chốt, ma trận nhầm lẫn, ba ảnh lỗi được giải thích và tệp checkpoint đi cùng các tham số tiền xử lý. Mô tả ít nhất một trường hợp ngoài phạm vi triển khai, chẳng hạn ảnh màu chụp nhiều chữ. Báo nguồn dữ liệu, seed, số epoch và phép tăng cường. Nếu lặp seed khác, ghi khoảng dao động trên validation.

## Ứng dụng thực tế

- Đọc mã tem sau khi từng ký tự được tách đúng.
- Số hóa phiếu điền tay dùng ma trận nhầm lẫn để tìm nhóm chữ cần kiểm tra lại.
- Kiểm tra sản xuất so điều kiện chuẩn và điều kiện lệch camera trước khi chọn mô hình.

## Tóm tắt

1. Chốt đầu vào, split và cách chấm trước khi huấn luyện.
2. So hai cấu hình trong cùng điều kiện để đọc tác động của augmentation.
3. Chọn theo validation, báo test sau khi chọn.
4. Đọc lỗi theo lớp và lưu weights cùng tiền xử lý.

```text
Ảnh và nhãn → chia train / val / test → học hai cấu hình
                                      → chọn trên validation
                                      → test → đọc lỗi → lưu → nạp
```

## Trắc nghiệm

### Nhớ và hiểu

1. Validation trong dự án dùng để làm gì? **A.** Chọn checkpoint và cấu hình · **B.** Gộp vào train sau mỗi batch · **C.** Sửa nhãn test · **D.** Thay optimizer tự động
2. Ô hàng 8 cột 3 của ma trận đếm gì? **A.** Nhãn 3 đoán 8 · **B.** Mọi nhãn 8 · **C.** Nhãn 8 đoán 3 · **D.** Tất cả sai
3. Đối chứng chính để đo augmentation trong dự án là gì? **A.** ResNet chuyển giao · **B.** CNN cùng kiến trúc, dùng ảnh gốc · **C.** Mô hình test · **D.** Một bộ 10 nhãn ngẫu nhiên
4. Checkpoint lưu kèm gì để tái tạo suy luận? **A.** Chỉ loss cuối · **B.** Tham số tiền xử lý và thứ tự lớp · **C.** Hình chụp notebook · **D.** Chỉ seed

### Vận dụng

5. Đúng 18 trên 20 mẫu. Accuracy bằng bao nhiêu? **A.** 18% · **B.** 80% · **C.** 90% · **D.** 100%
6. Validation sạch 90%, lệch 80%. Điểm chọn trong bài là gì? **A.** 10% · **B.** 80% · **C.** 85% · **D.** 90%
7. Bản đồ 32 × 2 × 2 trải phẳng có bao nhiêu số? **A.** 32 · **B.** 64 · **C.** 128 · **D.** 1.024
8. Hai cấu hình cùng điểm tốt nhất. Quy tắc bài chọn thế nào? **A.** Cấu hình đứng trước · **B.** Test cao hơn · **C.** Thêm test vào train · **D.** Dùng lớp có số lớn hơn

### Phân tích

9. Augmentation tăng điểm bản lệch nhưng giảm điểm gốc. Kết luận nào có cơ sở? **A.** Augmentation luôn thắng · **B.** Cần báo hai điểm và chọn theo mục tiêu sử dụng · **C.** Dùng điểm gốc thay cả hai kết quả · **D.** Đổi test để điểm cao hơn
10. Đổi transform vì đã thấy lỗi test và chấm lại cùng test. Điểm mới biểu thị gì? **A.** Ước lượng độc lập hoàn toàn · **B.** Đã dùng test để chọn, cần đánh giá cuối trên tập mới · **C.** Trọng số không đổi · **D.** Chỉ số test biến thành loss

## Bài tập thực hành

### Bài 1 · Đọc cặp nhầm phổ biến

Sau Ô 6. Sao chép ma trận, đặt đường chéo bằng 0. In nhãn thật, dự đoán và số ảnh của ô ngoài đường chéo lớn nhất.

```python
# TODO: Xóa đường chéo trong bản sao và tìm argmax.
```

### Bài 2 · Giải thích ảnh lỗi Digits

Sau Ô 6. Chọn tối đa ba ảnh đoán sai, vẽ ảnh 8 × 8 gốc và ghi nhãn thật lẫn dự đoán. Mô tả nét gây nhầm trên ít nhất một ảnh.

```python
# TODO: Tìm vị trí sai trong mảng và tra ảnh gốc bằng test_ids.
```

### Bài 3 · Thử phép xoay riêng

Sau Ô 5. Đề xuất cấu hình thứ ba và đo trên hai validation. Giữ split, CNN và ngân sách. Báo điểm hai điều kiện, giải thích giả thuyết và nêu cách thu thêm tập đánh giá nếu cấu hình thay đổi sau khi test đã mở.

```python
# TODO: Định nghĩa chính sách thứ ba rồi dùng fit và so trên validation.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Baseline ở dự án là gì? | CNN học từ ảnh gốc. |
| Chốt theo tập nào? | Validation. |
| Ma trận đọc hàng, cột theo gì? | Hàng thật, cột dự đoán. |
| Ghi gì cạnh weights? | Tiền xử lý và thứ tự nhãn. |
| Vì sao báo test gốc lẫn lệch? | Chúng đo hai điều kiện sử dụng. |

## Đọc thêm và chuẩn bị bài sau

CV2.7 thay đổi giả định về nhãn. Nếu một ảnh cần ghi đồng thời nhiều thuộc tính, phải đổi shape nhãn và loss như thế nào? [Thiết kế đầu ra và hàm mất mát](bai_cv2.07_dau_ra_ham_mat_mat.md)

## Đáp án và lời giải

### Trắc nghiệm

1. **A** — A là vai trò của tập chấm trong lúc phát triển. B, C, D không thuộc giao thức.
2. **C** — Hàng là thật, cột là đoán. A đảo, B lấy cả hàng, D cần tổng ngoài chéo.
3. **B** — B giữ kiến trúc và thay phép tăng cường. A đổi mô hình, C không phải cấu hình, D phá mục tiêu học.
4. **B** — B nối đúng đầu vào và ý nghĩa đầu ra. A, C, D thiếu thông tin cần thiết.
5. **C** — 18/20=90%. A lấy tử số làm phần trăm, B và D không khớp phép chia.
6. **C** — Lấy trung bình hai điểm bằng 85%. A lấy chênh lệch, B và D chỉ xét một điều kiện.
7. **C** — 32×2×2=128. A bỏ cả hai trục, B bỏ một trục, D dùng kích thước khác.
8. **A** — A là quy tắc hòa đã chốt. B dùng test để chọn, C rò rỉ, D không liên quan.
9. **B** — Hai điều kiện đổi theo hướng khác nhau. A khái quát quá mức, C mất thông tin, D thay chuẩn chấm.
10. **B** — Test đã tham gia phát triển. A sai về tính độc lập, C và D không suy ra.

### Bài 1 · Đọc cặp nhầm phổ biến

Nếu cực đại là 0, thông báo chưa có nhầm trên tập này.

```python
off_diagonal = cm.copy()
np.fill_diagonal(off_diagonal, 0)
row, col = np.unravel_index(off_diagonal.argmax(), cm.shape)
count = off_diagonal[row, col]
print((row, col, count) if count else "Chưa có nhầm")
```

### Bài 2 · Giải thích ảnh lỗi Digits

infer giữ thứ tự loader, nên vị trí i khớp test_ids[i].

```python
wrong = torch.where(actual != predicted)[0][:3].tolist()
for i in wrong:
    plt.imshow(data.images[test_ids[i]], cmap="gray", vmin=0, vmax=16)
    plt.title(f"Thật {actual[i].item()}, đoán {predicted[i].item()}")
    plt.axis("off")
    plt.show()
```

### Bài 3 · Thử phép xoay riêng

Xoay nhẹ không kèm dịch giúp khảo sát tác động của việc bỏ biến đổi dịch trong cấu hình tăng cường.

```python
rotation_only = T.RandomAffine(
    degrees=8, interpolation=T.InterpolationMode.BILINEAR, fill=0
)
row = fit(rotation_only)
print(f"Sạch {row['clean']:.1%}, lệch {row['shifted']:.1%}, "
      f"điểm {row['score']:.1%}")
```
