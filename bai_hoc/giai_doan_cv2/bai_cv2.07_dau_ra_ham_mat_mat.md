# Bài CV2.7 – Thiết kế đầu ra và hàm mất mát

## Sau bài này bạn có thể

- Chọn đầu ra khi mỗi ảnh có một lớp hoặc nhiều nhãn cùng lúc.
- Tính thử softmax, sigmoid và loss trên logits nhỏ.
- Kiểm tra shape, kiểu nhãn, trọng số lớp và ngưỡng dự đoán.

## Ôn nhanh

Ôn loss ở 3.5 và cách tạo 10 logits ở CV2.6. Buổi 1 ghép đúng đầu ra, mục tiêu và loss. Buổi 2 xử lý lớp hiếm và chọn quy tắc ra nhãn.

## Đố nhanh từ ảnh sản phẩm

Ảnh một chiếc áo có đúng một loại sản phẩm trong danh mục. Ảnh cũng có thể mang cả hai nhãn “có sọc” và “tay dài”. Nếu dùng cùng một đầu ra cho hai câu hỏi, mô hình có thể bị buộc chọn giữa hai thuộc tính cùng tồn tại.

## Trực giác

Câu hỏi chọn một đáp án buộc các lựa chọn cạnh tranh. Bảng kiểm cho phép đánh dấu nhiều ô, thậm chí bỏ trống hết. Hãy đọc cách ghi nhãn trước khi chọn lớp cuối của mạng.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Multi-class (đa lớp loại trừ nhau) | Mỗi mẫu có đúng một lớp. Ví dụ ảnh chữ số chỉ thuộc một trong 10 lớp. |
| Multi-label (đa nhãn) | Mỗi mẫu có thể có nhiều nhãn đồng thời. Ví dụ ảnh áo vừa có sọc vừa tay dài. |
| Logit (điểm thô) | Số thực do lớp cuối trả về. Điểm 2 chưa phải xác suất. |
| Class weight (trọng số lớp) | Tăng đóng góp của một lớp trong loss. Ví dụ mỗi mẫu lỗi hiếm được nhân trọng số 3. |
| Decision threshold (ngưỡng quyết định) | Mốc để bật một nhãn. Ví dụ dự đoán nhãn có sọc nếu xác suất ít nhất 0,6. |

### Một ảnh có đúng một lớp

Với B ảnh và C lớp, đầu ra là `[B, C]`. Nhãn chỉ số là tensor `long` shape `[B]`, có giá trị từ 0 đến C − 1. Đưa logits trực tiếp cho `CrossEntropyLoss`. Khi cần xác suất để đọc, dùng softmax trên trục lớp.

Với logit `z_i`, xác suất `p_i = exp(z_i) / sum(exp(z_j))`, trong đó mẫu số cộng mọi lớp `j`. Tất cả đại lượng đều không đơn vị. Nếu logits là `[0, ln(3)]`, mũ cho `[1, 3]`, xác suất là `[0,25; 0,75]`. Nhãn thật là lớp 1 thì loss `-ln(p_1) ≈ 0,288`. Khi chỉ cần lớp thắng, `argmax` trên logits và trên softmax cho cùng kết quả.

### Một ảnh có nhiều nhãn

Đầu ra `[B, C]` đi cùng nhãn float shape `[B, C]`, mỗi ô là 0 hoặc 1. Đưa logits cho `BCEWithLogitsLoss`, hàm đã gộp sigmoid. Khi dự đoán, sigmoid trên từng ô cho `p = 1/(1+exp(-z))`. Ví dụ `z = 0` cho `p = 0,5`. Với nhãn thật `y = 1`, BCE là `-ln(p) ≈ 0,693`. Với `y = 0`, BCE là `-ln(1-p)`. Các số này không đơn vị. Tổng các xác suất theo hàng có thể lớn hơn 1.

### Trọng số và ngưỡng

Trong đa lớp, `weight[c]` nhân loss của mẫu thuộc lớp `c`. Ví dụ hai mẫu có loss 0,2 và 0,6, trọng số tương ứng 1 và 3. Với nhãn chỉ số và phép giảm `mean`, PyTorch tính `(1*0,2 + 3*0,6)/(1+3) = 0,5`. Trong đa nhãn, `pos_weight[c]` chỉ nhân phần dương của nhãn `c`. Với 20 ảnh dương và 60 ảnh âm của một nhãn trên train, có thể thử tỉ lệ 3. Một nhãn không có dương cần xem lại dữ liệu thay vì chia cho 0. Dùng validation để đánh giá tác động của trọng số và chọn ngưỡng, ưu tiên từng nhãn khi đủ mẫu.

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Colab thường có sẵn PyTorch. Chạy riêng ô này nếu thiếu gói.

```python
%pip install torch scikit-learn
```

### Ô 1 – Đọc xác suất và loss đa lớp

Dữ liệu tự tạo. Một ảnh có hai điểm thô và nhãn thật là lớp 1.

```python
import math
import torch
import torch.nn.functional as F

z = torch.tensor([[0.0, math.log(3)]])
target = torch.tensor([1], dtype=torch.long)
prob = z.softmax(dim=1)
print([round(float(p), 3) for p in prob[0]],
      round(F.cross_entropy(z, target).item(), 3))
```

```text
[0.25, 0.75] 0.288
```

### Ô 2 – Dự đoán nhiều nhãn từ cùng một ảnh

Sau Ô 1. Đặt hai ngưỡng riêng cho hai thuộc tính. Một ảnh có thể bật cả hai.

```python
tags = torch.tensor([[2.0, 1.0], [-1.0, 2.0]])
tag_targets = torch.tensor([[1., 1.], [0., 1.]])
thresholds = torch.tensor([0.7, 0.6])
print((tags.sigmoid() >= thresholds).int().tolist())
tag_loss = F.binary_cross_entropy_with_logits(tags, tag_targets)
print(f"{tag_loss.item():.3f}")
```

```text
[[1, 1], [0, 1]]
0.220
```

### Ô 3 – Quan sát trọng số tác động ở đâu

Sau Ô 2. So từng ô BCE trước và sau khi tăng trọng số dương của nhãn sau. Sau đó kiểm tra loss đa lớp khi lớp 1 có trọng số 3.

```python
plain = F.binary_cross_entropy_with_logits(
    tags, tag_targets, reduction="none"
)
weighted = F.binary_cross_entropy_with_logits(
    tags, tag_targets, pos_weight=torch.tensor([1., 3.]), reduction="none"
)
print((weighted / plain).tolist())

class_logits = z.repeat(2, 1)
classes = torch.tensor([0, 1])
class_weights = torch.tensor([1., 3.])
items = F.cross_entropy(class_logits, classes, reduction="none")
sample_weights = class_weights[classes]
manual = (items * sample_weights).sum() / sample_weights.sum()
library = F.cross_entropy(class_logits, classes, weight=class_weights)
assert torch.allclose(manual, library)
print(round(library.item(), 3))
```

```text
[[1.0, 3.0], [1.0, 3.0]]
0.562
```

## Phân tích lỗi

- **Loss dùng sai shape.** In `logits.shape`, `target.shape`, `target.dtype` và vài nhãn ngay trước khi tính.
- **Đưa xác suất vào loss đã gộp.** Bỏ softmax hoặc sigmoid trước loss, giữ chúng ở bước suy luận.
- **Mọi ảnh đều trả đúng một nhãn thuộc tính.** Tìm `argmax` trong suy luận đa nhãn và thay bằng so ngưỡng từng cột.
- **Điểm lớp hiếm tăng nhưng cảnh báo nhầm tăng mạnh.** So precision và recall của lớp đó trên validation trước khi chọn trọng số.

## Ứng dụng thực tế

- Phân loại chữ số trên biểu mẫu dùng một lớp cho mỗi ô.
- Tìm kiếm hàng hóa gán nhiều thuộc tính đồng thời.
- Kiểm định bề mặt gán nhiều loại lỗi trên cùng một ảnh.

## Tóm tắt

- Chọn đầu ra theo cách các nhãn cùng xuất hiện.
- Dùng logits thô khi huấn luyện với hai loss đã gộp.
- Trọng số ảnh hưởng loss. Ngưỡng ảnh hưởng quyết định khi dự đoán.

```text
Câu hỏi → dạng nhãn → logits và loss → xác suất → quy tắc quyết định
```

## Trắc nghiệm

1. (Hiểu) Mỗi ảnh là đúng một chữ số. Bài toán thuộc dạng nào? A. Đa nhãn · B. Hồi quy · C. Đa lớp · D. Phân đoạn.
2. (Hiểu) Hàm nào áp lên từng logit khi đọc xác suất đa nhãn? A. Sigmoid · B. Softmax · C. Argmax · D. ReLU.
3. (Hiểu) Nhãn chỉ số cho CrossEntropyLoss thường dùng kiểu gì? A. Bool · B. Float16 · C. Chuỗi · D. Long.
4. (Hiểu) pos_weight nhân phần nào? A. Mọi logit · B. Phần loss của nhãn dương · C. Shape batch · D. Ngưỡng.
5. (Vận dụng) Softmax của [0, 0] là gì? A. [0, 0] · B. [1, 1] · C. [0,5; 0,5] · D. [0,25; 0,75].
6. (Vận dụng) Một batch 8 ảnh, ba nhãn độc lập. Shape target là gì? A. [8, 3] · B. [8] · C. [3] · D. [3, 8, 3].
7. (Vận dụng) Sigmoid của 0 bằng bao nhiêu? A. 0 · B. 1 · C. 0,25 · D. 0,5.
8. (Vận dụng) Có 15 dương và 45 âm. Tỉ lệ âm trên dương là bao nhiêu? A. 1/3 · B. 3 · C. 60 · D. 30.
9. (Phân tích) Mô hình đa nhãn ra [0,8; 0,7] và hai ngưỡng đều 0,6. Kết quả nào đúng? A. Chỉ nhãn đầu · B. Chỉ nhãn sau · C. Cả hai · D. Không nhãn nào.
10. (Phân tích) Recall lớp hiếm tăng nhưng precision giảm. Chọn cấu hình dựa vào gì? A. Một lần xem train · B. Độ dài tên lớp · C. Chỉ recall · D. Chi phí sai và cả hai số đo trên validation.

## Bài tập thực hành

### Cơ bản

Sau Ô 1, đổi nhãn thật thành 0. Tính tay rồi dùng loss để đối chiếu.

```python
# TODO: Tạo nhãn lớp 0 và in loss.
```

### Trung bình

Sau Ô 1, dùng 8 ảnh Digits. Sinh điểm thô bằng một lớp tuyến tính rồi kiểm tra shape và tính loss. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
# TODO: Đổi 8 ảnh 8 × 8 thành ma trận và cho qua head 10 lớp.
```

### Thử thách

Tạo một bảng điểm nhiều nhãn có cả dương lẫn âm. Báo số báo nhầm và bỏ sót theo nhãn tại hai bộ ngưỡng.

```python
# TODO: Chạy hai bộ ngưỡng và tính lỗi theo cột.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Logit nằm trong [0, 1] chứ? | Logit là số thực bất kỳ. |
| Đa lớp chỉ số dùng loss nào? | CrossEntropyLoss. |
| Đa nhãn dùng loss nào? | BCEWithLogitsLoss. |
| Softmax chuẩn hóa theo trục nào? | Trục lớp. |
| Tập nào dùng chọn ngưỡng? | Validation. |

## Đọc thêm và chuẩn bị bài sau

CV2.8 xem tác động của cách chia ảnh và giữ nguồn độc lập. [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)

## Đáp án và lời giải

1. **C.** Mỗi ảnh chỉ có một lớp. A cho phép nhiều nhãn, B dự đoán số liên tục, D gán theo pixel.
2. **A.** Sigmoid đổi từng điểm thành xác suất. B chuẩn hóa cả hàng, C lấy chỉ số, D có thể vượt 1.
3. **D.** Long biểu diễn chỉ số. A và B không phải kiểu nhãn chỉ số trong phép tính này, C chưa được mã hóa.
4. **B.** Nó tác động phần dương trong BCE. A, C và D không phải phép nhân của loss này.
5. **C.** Hai mũ bằng nhau nên chia đều. A dùng logits gốc, B chưa chuẩn hóa, D thuộc hai logits khác nhau.
6. **A.** Mỗi ảnh có ba ô. B chỉ chứa một chỉ số, C mất batch, D thừa chiều.
7. **D.** Mẫu số là 2. A, B và C không bằng giá trị đó.
8. **B.** 45 chia 15 bằng 3. A chia ngược, C cộng, D trừ.
9. **C.** Cả hai vượt ngưỡng. A và B áp ràng buộc chọn một, D bỏ qua cả hai điểm.
10. **D.** Cần cân nhắc hai kiểu lỗi. A dùng nhầm tập, B không liên quan, C bỏ qua báo nhầm.

### Lời giải thực hành

Sau các ô chính. Lớp 0 có xác suất 0,25 nên loss khoảng 1,386. Lớp tuyến tính chưa được huấn luyện nên chỉ dùng để kiểm tra hợp đồng đầu vào.

```python
from sklearn.datasets import load_digits
from torch import nn

print(round(F.cross_entropy(z, torch.tensor([0])).item(), 3))
digits = load_digits()
x = torch.tensor(digits.data[:8], dtype=torch.float32) / 16
y = torch.tensor(digits.target[:8], dtype=torch.long)
torch.manual_seed(27)
logits = nn.Linear(64, 10)(x)
print(tuple(logits.shape), tuple(y.shape), F.cross_entropy(logits, y).item())
```

Ví dụ thử thách dùng hai ngưỡng chung để thấy đánh đổi. Nâng ngưỡng loại các dự đoán yếu và có thể bỏ sót dương.

```python
scores = torch.tensor([[.8, .6], [.4, .7], [.6, .2], [.3, .5]])
expected = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]]).bool()
for limit in (.5, .7):
    active = scores >= limit
    print(limit, (active & ~expected).sum(0).tolist(),
          (~active & expected).sum(0).tolist())
```

```text
0.5 [0, 1] [0, 0]
0.7 [0, 0] [1, 1]
```
