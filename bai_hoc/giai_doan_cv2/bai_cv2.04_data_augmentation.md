# Bài CV2.4 – Tăng cường dữ liệu ảnh

> **CV2 · 1 buổi** · Chọn biến đổi theo ý nghĩa nhãn và kiểm tra dữ liệu thật trước khi huấn luyện.

## Sau bài này bạn có thể

- Phân biệt tiền xử lý cố định với tăng cường ngẫu nhiên lúc huấn luyện.
- Chọn biến đổi phù hợp với những thay đổi thực tế của ảnh và điều kiện giữ nhãn.
- Chia dữ liệu trước, sau đó gắn pipeline riêng cho train và validation.
- Phát hiện biến đổi quá mạnh bằng hình ảnh và phép đo.

## Ôn nhanh

1 buổi. Chốt phép biến đổi giữ nhãn, so ảnh gốc và ảnh biến đổi, rồi kiểm tra tính cố định của validation.

CV1.5 đã xoay ảnh và chọn nội suy. Bài 1.11 đã chia train, validation, test. Bài 2.6 giải thích overfitting. CV2.2 dùng Digits để kiểm tra một CNN.

## Tình huống thực tế

Một bộ đọc chữ số hoạt động tốt trên số viết ngay giữa ô, nhưng giảm điểm khi camera lệch nhẹ. Bạn định xoay ảnh train. Xoay nhẹ mô phỏng được lỗi đặt giấy. Xoay nửa vòng có thể khiến một số 6 trông giống 9. Cần chốt mục tiêu biến đổi trước khi chọn khoảng góc.

## Trực giác

Hãy tập đọc cùng một chữ ở vài góc nhìn hợp lệ. Nhãn được giữ khi cách chụp thay đổi mà nội dung chữ vẫn đọc được. Người chấm dùng một đề cố định để các lần thử so được với nhau.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Data augmentation | Tăng cường dữ liệu | Xoay ảnh train trong khoảng −10° đến +10°. |
| Label preservation | Giữ nguyên ý nghĩa nhãn | Dịch số 3 sang phải một pixel mà vẫn đọc là 3. |
| Distribution shift | Dịch chuyển phân phối | Camera mới thường chụp ảnh lệch hơn camera dùng để thu tập train. |
| Data leakage | Rò rỉ dữ liệu | Bản xoay của cùng ảnh nằm ở train và validation. |
| Ablation | Thí nghiệm thay một thành phần | Giữ CNN và split, chỉ thay việc bật tăng cường. |

### Chọn phép theo điều kiện sử dụng

| Biến đổi | Khi phù hợp | Điều nên xem |
|---|---|---|
| Xoay hoặc dịch nhẹ | Tài liệu đặt lệch. | Nét ở mép có bị cắt, chữ còn đọc được. |
| Thay đổi độ sáng nhẹ | Sản phẩm chụp lúc đèn sáng yếu khác nhau. | Nét hoặc màu dùng làm dấu hiệu nhãn còn rõ. |
| Cắt và đổi kích thước nhẹ | Vật có thể thực sự nằm lệch trong ảnh. | Phần bị cắt có chứa vật hoặc đặc trưng chính hay không. |
| Lật ngang | Một số lớp ảnh tự nhiên đối xứng về ý nghĩa. | Chữ, chiều trái/phải và dấu hướng có thể đổi nhãn. |

Tham số dịch `translate=(a,b)` của RandomAffine là giới hạn theo tỉ lệ của chiều rộng và cao. `a,b` không có đơn vị. Trên ảnh 16 × 16, `a=0,125` cho giới hạn ngang `16×0,125=2` pixel. Nếu nét nằm tại cột 15 mà dịch phải 2, vị trí mới là 17, vượt ảnh có cột 0–15. Vùng ngoài ảnh được điền giá trị `fill`. Trong ảnh chữ sáng nền đen, `fill=0` giữ đúng màu nền. [Tham số RandomAffine](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.RandomAffine.html)

### Chia trước, biến đổi sau

Chia bằng **sample ID** (mã mẫu), ví dụ chỉ số ảnh gốc trong Digits. Với ảnh cùng người viết hoặc cùng clip, chia theo nhóm nguồn nếu có mã nhóm. Sau đó gắn biến đổi ngẫu nhiên cho tập train. Validation và test dùng chính sách đánh giá cố định, thường là tiền xử lý theo kích thước và chuẩn hóa đã chốt. Nếu sinh thêm ảnh kiểm tra lệch góc, dùng một phép biến đổi cố định cho cả hai mô hình và báo kết quả riêng.

Tăng cường trực tuyến (on-the-fly augmentation) áp phép khi lấy mẫu. Một ảnh có thể có bản khác vào epoch kế tiếp. Dataset vẫn trả cùng số ID. Với 120 ảnh và batch 32, một epoch có `ceil(120/32)=4` batch khi giữ batch cuối. `ceil` làm tròn lên, 120 là số ảnh train, 32 là sức chứa batch. Bật biến đổi trực tuyến không tự nhân số batch.

Các mẫu có thể nhìn khác vì tham số ngẫu nhiên. Khi so mô hình, giữ split, seed khởi tạo, ngân sách huấn luyện và dữ liệu đánh giá. Xem ảnh biến đổi trước rồi mới tin vào con số validation.

## Thực hành trên Colab

Mở một notebook mới. Chạy các ô theo thứ tự. Các ô mẫu chạy trên CPU. Chạy lại từ đầu để đặt lại seed.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install torch torchvision scikit-learn matplotlib
```

### Ô 1 – Nạp dữ liệu và tiền xử lý cố định

Ô đầu tiên. Digits có ảnh xám 8 × 8. Phóng ra 16 × 16 để có bước dịch nhỏ hơn theo tỉ lệ. Các tensor là NCHW và cường độ 0–1. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(24)
torch.set_num_threads(2)
data = load_digits()
raw = torch.tensor(data.images, dtype=torch.float32)[:, None] / 16
images = F.interpolate(raw, (16, 16), mode="bilinear", align_corners=False)
labels = torch.tensor(data.target, dtype=torch.long)
print(tuple(images.shape), labels.dtype)
```

```text
(1797, 1, 16, 16) torch.int64
```

### Ô 2 – Chia bằng ID và gắn transform đúng tập

Sau Ô 1. Train có phép affine ngẫu nhiên. Validation dùng tensor đã tiền xử lý ở Ô 1. Chọn sample riêng trước khi gọi transform.

```python
train_ids, val_ids = train_test_split(
    np.arange(len(labels)), test_size=0.2, random_state=24,
    stratify=data.target
)
augment = T.RandomAffine(
    degrees=10, translate=(0.125, 0.125), fill=0,
    interpolation=T.InterpolationMode.BILINEAR
)

class DigitsView(Dataset):
    def __init__(self, ids, transform=None):
        self.ids = ids
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        index = self.ids[i]
        image = images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, labels[index]

train = DigitsView(train_ids, augment)
val = DigitsView(val_ids)
assert not np.intersect1d(train_ids, val_ids).size
assert torch.equal(val[0][0], val[0][0])
xb, yb = next(iter(DataLoader(train, batch_size=32)))
print("Kích thước tập:", len(train), len(val))
print("Batch:", tuple(xb.shape), tuple(yb.shape))
```

```text
Kích thước tập: 1437 360
Batch: (32, 1, 16, 16) (32,)
```

### Ô 3 – Xem các biến thể của cùng một nhãn

Sau Ô 2. Lấy một ảnh số 6 trong train. Nhìn xem biến thể nhẹ có giữ nét. Ảnh lật và ảnh xoay mạnh dùng để kiểm tra giới hạn.

```python
from torchvision.transforms import functional as TF

idx = next(i for i, index in enumerate(train_ids) if labels[index] == 6)
original = images[train_ids[idx]]
samples = [original, *(train[idx][0] for _ in range(3)),
           TF.hflip(original), TF.rotate(original, 180)]
titles = ["Gốc", "Nhẹ 1", "Nhẹ 2", "Nhẹ 3", "Lật ngang", "Xoay 180°"]
fig, axes = plt.subplots(2, 3, figsize=(8, 5))
for ax, image, title in zip(axes.flat, samples, titles):
    ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Ô 4 – Đo lượng nét còn trong khung khi dịch

Sau Ô 3. So ảnh gốc với bản dịch sang phải 2 và 6 pixel. Dùng tổng cường độ làm chỉ dấu nét bị cắt, do thao tác chỉ dịch nguyên pixel và điền 0.

```python
def shifted(image, dx):
    return TF.affine(image, angle=0, translate=[dx, 0],
                     scale=1, shear=[0, 0], fill=0)

for dx in (0, 2, 6):
    ratio = shifted(original, dx).sum() / original.sum()
    print(f"Dịch {dx} px, tổng cường độ còn {ratio.item():.1%}")
```

```text
Dịch 0 px, tổng cường độ còn 100.0%
Dịch 2 px, tổng cường độ còn 99.7%
Dịch 6 px, tổng cường độ còn 77.9%
```

### Ô 5 – Kiểm tra ảnh đánh giá có cố định

Sau Ô 4. Đọc cùng một ID ở hai lượt cho mỗi tập. Dùng seed cục bộ để chạy lại ví dụ mà vẫn giữ trạng thái ngẫu nhiên bên ngoài ô.

```python
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(51)
    train_a, train_label_a = train[0]
    train_b, train_label_b = train[0]
val_a, val_label_a = val[0]
val_b, val_label_b = val[0]
print("Hai lượt train giống ảnh:", torch.equal(train_a, train_b))
print("Hai lượt val giống ảnh:", torch.equal(val_a, val_b))
assert train_label_a == train_label_b and val_label_a == val_label_b
assert torch.equal(val_a, val_b)
```

```text
Hai lượt train giống ảnh: False
Hai lượt val giống ảnh: True
```

**Tự kiểm tra.** Khi ảnh train thay đổi nhưng nhãn vẫn vậy, nhìn nét gần mép để quyết định mức xoay hay dịch còn giữ được ý nghĩa của chữ số.

## Phân tích kết quả và lỗi

Ở Ô 4, chữ số được chọn gần như giữ tổng cường độ khi dịch 2 pixel. Khi dịch 6 pixel, chỉ còn 77,9%. Hãy mở cặp ảnh để xem nét mất nằm ở đâu. Một ảnh khác có thể nằm sát biên hơn và mất nhiều nét ngay với 2 pixel. Vì thế, lời giải bài 3 đo trên một nhóm ảnh và báo cả trung bình lẫn số trường hợp bị ảnh hưởng nhiều.

| Dấu hiệu | Cách đọc và sửa |
|---|---|
| Validation thay đổi dù mô hình cố định | Đọc một ID hai lần. Kiểm tra transform ngẫu nhiên có bị dùng trên validation. |
| Validation cao bất thường | Kiểm tra ID gốc hoặc nhóm thu thập có giao nhau giữa các tập. |
| Khi tăng góc, chữ bắt đầu giống nhãn khác | Vẽ lưới ảnh trước/sau. Giảm biên độ và loại phép phá nhãn. |
| Đa số ảnh có viền khác nền | Sửa fill và thứ tự chuẩn hóa. Giá trị 0 sau chuẩn hóa có thể mang nghĩa khác 0 trước chuẩn hóa. |

## Ứng dụng thực tế

- Đọc chữ viết tay dùng phép nghiêng vừa đủ để mô phỏng cách viết.
- Kiểm tra sản xuất mô phỏng mức sáng hợp lệ từ cùng kiểu đèn.
- Phân loại ảnh sản phẩm mô phỏng vị trí chụp trong giới hạn vật còn nhìn thấy.

## Tóm tắt

1. Mỗi phép biến đổi cần phù hợp với nguồn thay đổi ngoài thực tế.
2. Xem ảnh để xác nhận ý nghĩa nhãn còn giữ được.
3. Chia theo ảnh gốc hoặc nhóm trước khi biến đổi.
4. Giữ dữ liệu chấm điểm cố định khi so mô hình.

```text
ID ảnh gốc → chia tập → train: tiền xử lý + biến đổi ngẫu nhiên
                     → val/test: tiền xử lý cố định
                     → xem ảnh và so chỉ số
```

## Trắc nghiệm

### Nhớ và hiểu

1. Tăng cường dữ liệu làm gì? **A.** Thay nhãn tùy ý · **B.** Sinh biến thể hợp lệ của ảnh train · **C.** Gộp train với test · **D.** Tăng số lớp mô hình
2. Biến đổi ngẫu nhiên trong bài được gắn vào tập nào? **A.** Train · **B.** Validation · **C.** Test · **D.** Cả ba luôn
3. Ví dụ rò rỉ là gì? **A.** Cùng kích thước chuẩn · **B.** Dùng seed cố định · **C.** Hai bản của cùng ảnh gốc ở train và val · **D.** Giữ val cố định
4. Fill trong phép affine đặt ở đâu? **A.** Vùng cần điền do biến đổi ra ngoài ảnh nguồn · **B.** Tên lớp · **C.** Trục batch · **D.** Toàn bộ ảnh luôn

### Vận dụng

5. Ảnh rộng 16, cận dịch ngang 0,125. Cận theo pixel là bao nhiêu? **A.** 0,125 · **B.** 1 · **C.** 2 · **D.** 8
6. Train 120 ảnh, batch 32, giữ batch cuối. Số batch là? **A.** 3 · **B.** 4 · **C.** 8 · **D.** 120
7. Muốn kiểm tra validation có ngẫu nhiên, thử gì trực tiếp? **A.** Đọc cùng ID hai lần và kiểm tra thiết lập transform · **B.** Tăng epoch · **C.** Đổi optimizer · **D.** Tăng số lớp
8. Xoay ảnh số 6 một nửa vòng. Nhãn nên xử lý thế nào khi dùng augmentation giữ nhãn? **A.** Tự giữ 6 cho mọi ảnh · **B.** Thêm vào validation · **C.** Loại phép xoay mạnh khỏi chính sách giữ nhãn · **D.** Đổi mọi 6 thành 9

### Phân tích

9. Muốn biết augmentation có giúp không, cách so nào rõ nhất? **A.** Đổi đồng thời CNN và augmentation · **B.** Giữ split và CNN, chỉ đổi augmentation · **C.** Mỗi mô hình dùng một test khác · **D.** So loss train với accuracy validation
10. Ảnh sau dịch nhìn ổn nhưng mất một phần nét. Việc nào tốt hơn? **A.** Tăng biên độ tiếp · **B.** Chỉ nhìn accuracy train · **C.** Xem cặp trước/sau ở biên và đo phần bị mất · **D.** Đổi tên nhãn

## Bài tập thực hành

### Bài 1 · Tính cận dịch

Sau Ô 2. Tính cận dịch ngang và dọc của cấu hình hiện tại, in theo pixel.

```python
# TODO: Lấy H, W và nhân với tỉ lệ dịch của augment.
```

### Bài 2 · Kiểm tra một chữ sát mép trên Digits

Sau Ô 4. Chọn một ảnh train có nét gần bên phải. Vẽ gốc và bản dịch 2 pixel. Giải thích ảnh còn giữ nhãn hay không.

```python
# TODO: Chọn ID từ train_ids, vẽ cặp và đo tỉ lệ tổng cường độ.
```

### Bài 3 · Đo chính sách dịch trên một nhóm ảnh

Sau Ô 4. Dùng ít nhất 50 ảnh train để so hai cận dịch. Báo một con số tổng hợp và số mẫu mất hơn 10% tổng cường độ trong phép thử.

```python
# TODO: Chọn các ID cố định, đo tỉ lệ mỗi ảnh và tổng hợp.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Augmentation cần giữ gì? | Ý nghĩa của nhãn. |
| Chia tập trước hay sau biến đổi? | Trước. |
| Ảnh train có thể thay đổi giữa epoch không? | Có, nếu biến đổi lúc lấy mẫu. |
| Vì sao giữ validation cố định? | Để so các lần thử công bằng. |
| Khi nào lật ngang có thể sai? | Khi hướng hoặc chữ quyết định nhãn. |

## Đọc thêm và chuẩn bị bài sau

Nếu có ít ảnh dù đã tăng cường, ta có thể dùng thân CNN đã học từ tập lớn như thế nào? CV2.5 kiểm tra hai cách chuyển giao.

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — B mô phỏng biến đổi đầu vào. A phá nhãn, C rò rỉ, D đổi mô hình.
2. **A** — Train cần biến thể. Validation và test dùng chính sách cố định, nên B, C và D sai trong bài.
3. **C** — C làm hai tập phụ thuộc. A, B, D là thao tác hợp lệ.
4. **A** — A mô tả ô không có mẫu nguồn. B, C, D nhầm phạm vi fill.
5. **C** — 16×0,125=2. A là tỉ lệ, B và D sai hệ số.
6. **B** — Ba batch đầy và một batch cuối. A bỏ batch cuối, C đếm gấp, D là số mẫu.
7. **A** — A kiểm tra đường lấy mẫu. B, C, D không kiểm tra dữ liệu.
8. **C** — Xoay lớn có thể đổi cách đọc. A giữ nhãn thiếu căn cứ, B đưa ảnh lỗi vào phần chấm, D đổi nhãn hàng loạt không phù hợp.
9. **B** — B cô lập biến đang thử. A và C làm nhiều thứ đổi, D so khác tập và khác thước đo.
10. **C** — C kiểm tra tác động trực tiếp. A có thể cắt hơn, B khó xác định nguyên nhân, D không khôi phục nét.

### Bài 1 · Tính cận dịch

Hai trục đều có cận 2 pixel.

```python
h, w = images.shape[-2:]
dx, dy = augment.translate
print(w * dx, h * dy)
```

### Bài 2 · Kiểm tra một chữ sát mép trên Digits

Có thể chọn ảnh có tổng cường độ lớn ở hai cột phải, rồi đưa kết luận dựa trên hình.

```python
edge_ids = images[train_ids, :, :, -2:].sum(dim=(1, 2, 3))
index = train_ids[edge_ids.argmax().item()]
digit = images[index]
right = shifted(digit, 2)
print(labels[index].item(), round((right.sum() / digit.sum()).item(), 3))
fig, axes = plt.subplots(1, 2)
for ax, image in zip(axes, (digit, right)):
    ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
plt.show()
```

### Bài 3 · Đo chính sách dịch trên một nhóm ảnh

So cùng 100 ảnh với dịch phải cố định. Mốc 10% là chỉ dấu để mở ảnh kiểm tra, cần xem ảnh để đánh giá nhãn.

```python
batch = images[train_ids[:100]]
before = batch.sum(dim=(1, 2, 3))
for dx in (2, 6):
    after = shifted(batch, dx).sum(dim=(1, 2, 3))
    kept = after / before
    print(dx, round(kept.mean().item(), 3), int((kept < 0.90).sum()))
```
