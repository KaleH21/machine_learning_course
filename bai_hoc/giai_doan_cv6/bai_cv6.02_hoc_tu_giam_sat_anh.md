# Bài CV6.2 – Học tự giám sát cho ảnh

> **CV6 · 2 buổi** · Buổi 1 so hai tín hiệu tự giám sát. Buổi 2 huấn luyện encoder nhỏ và chấm bằng đầu tuyến tính.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Tạo cặp đối sánh từ hai biến thể của cùng ảnh.
- Tạo mục tiêu tái tạo chỉ trên vùng bị che.
- So hai encoder cố định bằng cùng số nhãn ở tác vụ đích.

## Ôn nhanh kiến thức cần có

CV2.4 trình bày tăng cường dữ liệu. CV2.5 dùng encoder đã học. CV6.1 tách patch. Ôn cross-entropy ở 3.5.

## Mở đầu

Một kho có nhiều ảnh linh kiện nhưng ít nhãn lỗi. Bạn cần biến dữ liệu chưa gán nhãn thành tín hiệu học, sau đó dùng ít nhãn để xem biểu diễn giúp nhận dạng đến đâu.

## Trực giác

Một bài tập là nhận ra hai ảnh chụp của cùng vật dù ảnh sáng tối khác nhau. Bài tập khác là xem ảnh bị che và đoán phần mất. Hai bài buộc người học giữ lại các loại thông tin khác nhau.

## Lý thuyết chi tiết

### Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ý nghĩa | Ví dụ |
|---|---|---|---|
| Self-supervised learning | Học tự giám sát | Tạo mục tiêu từ dữ liệu đầu vào. | Dùng vùng pixel bị che làm đích học. |
| Contrastive learning | Học đối sánh | Đưa cặp dương gần hơn các ứng viên âm theo điểm tương đồng. | Hai bản biến đổi của một ảnh là cặp dương. |
| Masked image modeling | Mô hình hóa ảnh bị che | Dự đoán nội dung hoặc đặc trưng của vùng bị che. | Khôi phục patch trên ảnh chữ số. |
| Linear probe | Đầu dò tuyến tính | Huấn luyện bộ phân lớp tuyến tính trên encoder cố định. | Dùng 10 ảnh có nhãn mỗi lớp. |

### Hai mục tiêu

Một cách lấy cặp dương là biến đổi độc lập cùng ảnh hai lần. Trong một batch B ảnh, so embedding chuẩn hóa $z_i,z'_j$ qua ma trận $s_{ij}=z_i^Tz'_j/\tau$. $\tau>0$ là nhiệt độ không đơn vị. Dùng hàng i như bài phân loại với cột đúng i. Ví dụ cosine của cặp đúng 0,8 và cặp cạnh tranh 0,4, $\tau=0,2$ thì logits là 4 và 2. Xác suất cặp đúng là $e^4/(e^4+e^2)\approx0,881$. Trong bài, tính cross-entropy theo cả hai hướng. SimCLR gốc dùng toàn bộ cặp trong batch theo giao thức riêng. Cặp khác ảnh vẫn có thể cùng lớp, tạo âm giả. [SimCLR](https://proceedings.mlr.press/v119/chen20j.html)

Tái tạo bị che cung cấp chính pixel gốc làm mục tiêu. Nếu hai giá trị bị che là 0,8 và 0,2 trong thang [0,1], dự đoán 0,6 và 0,3 thì MSE chỉ vùng che bằng $(0,04+0,01)/2=0,025$. Bài dùng patch 2 × 2, che từng patch và thêm cờ vị trí che. MAE gốc đưa riêng patch nhìn thấy vào encoder và dùng decoder nhẹ để tái tạo. Bài rút gọn dùng MLP trên lưới cố định. [Masked Autoencoders](https://arxiv.org/abs/2111.06377)

### Giao thức so sánh

Fit hai encoder bằng các ảnh train và bỏ qua nhãn trong bước này. Lấy cùng 10 ảnh có nhãn mỗi lớp để fit linear probe. Tập test không vào bước học hoặc chọn cấu hình. Khi trích đặc trưng ảnh nguyên, cờ che toàn 0. Báo đối chứng encoder cùng khởi tạo ngẫu nhiên. Một seed và tập nhỏ kiểm tra quy trình, khả năng chuyển miền cần phép thử riêng.

## Thực hành Colab

### Ô 1 – Tính hai tín hiệu học bằng tay

Python chuẩn. Cosine và giá trị pixel lấy từ ví dụ mô phỏng.

```python
from math import exp
from statistics import mean

correct, other = 0.8 / 0.2, 0.4 / 0.2
print(round(exp(correct) / (exp(correct) + exp(other)), 3))
actual, reconstructed = [0.8, 0.2], [0.6, 0.3]
print(round(mean((a - b) ** 2 for a, b in zip(actual, reconstructed)), 3))
```

```text
0.881
0.025
```

### Ô 2 – Chia ảnh thật và tạo encoder

Dùng torch và scikit-learn. Chạy độc lập. Digits có 1.797 ảnh 8 × 8 với giá trị 0–16. Seed 26 và split phân tầng. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.manual_seed(26)
digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = digits.target
train, test = train_test_split(range(len(y)), test_size=0.25,
                               stratify=y, random_state=26)


def encoder():
    return nn.Sequential(nn.Linear(128, 96), nn.ReLU(), nn.Linear(96, 32))


def encode(net, values, mask=None):
    # Cờ che giúp phân biệt pixel thực bằng 0 và pixel bị ẩn.
    if mask is None:
        mask = torch.zeros_like(values)
    return net(torch.cat((values, mask.to(values.dtype)), dim=1))


base = encoder()
contrast = encoder()
masked = encoder()
contrast.load_state_dict(base.state_dict())
masked.load_state_dict(base.state_dict())
print(len(train), len(test))
```

```text
1347 450
```

### Ô 3 – Huấn luyện theo hai mục tiêu

Chạy sau ô 2. Gọi hàm fit cho mỗi mục tiêu với seed và thứ tự batch xác định. Không sử dụng nhãn trong ô này. Loss của hai nhiệm vụ có thang khác nhau.

```python
from statistics import mean

def perturb(batch, generator):
    noise = torch.randn(batch.shape, generator=generator)
    gain = 0.8 + 0.4 * torch.rand((len(batch), 1), generator=generator)
    return (batch * gain + 0.12 * noise).clamp(0, 1)


def pretrain(net, objective):
    rng = torch.Generator().manual_seed(27)
    head = nn.Linear(32, 64 if objective == "che" else 32)
    optimizer = torch.optim.Adam([*net.parameters(), *head.parameters()],
                                 lr=0.003)
    samples = x[train]
    for epoch in range(8):
        losses = []
        for idx in torch.randperm(len(samples), generator=rng).split(128):
            batch = samples[idx]
            if objective == "che":
                patches = torch.rand((len(batch), 4, 4), generator=rng)
                hidden = (patches < 0.6).repeat_interleave(2, dim=1)
                hidden = hidden.repeat_interleave(2, dim=2).flatten(1)
                encoded = encode(net, batch.masked_fill(hidden, 0), hidden)
                predicted = head(encoded)
                loss = F.mse_loss(predicted[hidden], batch[hidden])
            else:
                views = [perturb(batch, rng) for _ in range(2)]
                a, b = [F.normalize(head(encode(net, v))) for v in views]
                scores = a @ b.T / 0.2
                pairs = torch.arange(len(batch))
                loss = (F.cross_entropy(scores, pairs)
                        + F.cross_entropy(scores.T, pairs)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch in (0, 7):
            print(objective, epoch + 1, round(mean(losses), 3))


pretrain(contrast, "doi_sanh")
pretrain(masked, "che")
```

```text
doi_sanh 1 3.156
doi_sanh 8 1.637
che 1 0.147
che 8 0.064
```

### Ô 4 – So encoder cố định

Chạy sau ô 3. Mỗi lớp lấy 10 mẫu từ train phân tầng đã xáo. Cùng lớp logistic cho cả ba encoder. Điểm cụ thể có thể thay đổi theo phiên bản thư viện.

```python
from sklearn.linear_model import LogisticRegression

labeled = [idx for label in range(10)
           for idx in [i for i in train if y[i] == label][:10]]
for name, net in (("ngẫu nhiên", base), ("đối sánh", contrast),
                  ("tái tạo che", masked)):
    net.eval().requires_grad_(False)
    with torch.inference_mode():
        train_z = encode(net, x[labeled]).numpy()
        test_z = encode(net, x[test]).numpy()
    probe = LogisticRegression(max_iter=1000).fit(train_z, y[labeled])
    print(name, train_z.shape, round(probe.score(test_z, y[test]), 3))
```

```text
ngẫu nhiên (100, 32) 0.604
đối sánh (100, 32) 0.847
tái tạo che (100, 32) 0.733
```

Cả hai encoder đã học cải thiện accuracy so với khởi tạo ngẫu nhiên trong lần chạy này. Đầu dò dùng cùng 100 nhãn, chấm cùng 450 ảnh. Mức chênh phụ thuộc phép biến đổi, ngân sách nhãn và seed.

## Lỗi thường gặp

- Tăng cường xóa dấu hiệu phân biệt. Xem ảnh sau biến đổi và tránh phép lật làm đổi nghĩa chữ số.
- Chấm MSE trên cả phần đã nhìn thấy. Tách vùng che bằng mask boolean.
- Tinh chỉnh luôn encoder trong phép so linear probe. Tắt gradient và giữ cách lấy nhãn cố định.

## Ứng dụng thực tế

- Học đặc trưng từ ảnh chưa gán nhãn cho kiểm tra sản xuất.
- Dùng kho ảnh bản đồ giàu dữ liệu và ít nhãn để khởi tạo bộ phân loại.

## Tóm tắt

- Đối sánh học qua cặp ảnh đã biến đổi.
- Tái tạo bị che học dự đoán thông tin thiếu.
- Linear probe so encoder cố định theo cùng dữ liệu đích.

```text
Ảnh chưa dùng nhãn → hai view hoặc patch che → encoder
Ảnh có ít nhãn → encoder cố định → đầu tuyến tính → test
```

## Trắc nghiệm

### Nhớ và hiểu

**Câu 1.** Tự giám sát lấy mục tiêu từ đâu?

- A. Dữ liệu
- B. Chỉ thời gian chạy
- C. Nhãn test bắt buộc
- D. Tên thư mục

**Câu 2.** Hai biến thể của cùng ảnh trong bài là cặp gì?

- A. Âm
- B. Dương
- C. Chưa hợp lệ luôn
- D. Không so được

**Câu 3.** Linear probe thay trọng số nào?

- A. Tất cả encoder
- B. Chỉ patch
- C. Đầu tuyến tính
- D. Seed

**Câu 4.** Loss tái tạo trong bài chấm ở đâu?

- A. Chỉ nền
- B. Ảnh test
- C. Chỉ phần nhìn thấy
- D. Pixel bị che

### Vận dụng

**Câu 5.** Cosine 0,8 và nhiệt độ 0,2 cho logit bao nhiêu?

- A. 4
- B. 0,16
- C. 1
- D. 0,6

**Câu 6.** Cặp đúng nằm cột nào ở hàng i của ma trận ô 3?

- A. 0
- B. i
- C. i+1
- D. B luôn

**Câu 7.** Hai sai số 0,2 và −0,1 có MSE?

- A. 0,05
- B. 0,01
- C. 0,025
- D. 0,15

**Câu 8.** 10 lớp, 10 nhãn mỗi lớp. Probe dùng bao nhiêu ảnh?

- A. 10
- B. 450
- C. 1347
- D. 100

### Phân tích

**Câu 9.** Hai ảnh khác nhau cùng lớp bị xem là âm. Đây là trường hợp gì?

- A. Âm giả
- B. Không phải cặp
- C. Dương do cùng chỉ số
- D. Lỗi cú pháp

**Câu 10.** Loss tái tạo thấp nhất có đảm bảo accuracy probe cao nhất?

- A. Có với mọi dữ liệu
- B. Cần đo trên tác vụ đích
- C. Có nếu cùng seed
- D. Có nếu tăng số patch

## Bài tập thực hành

### Bài 1 – Cơ bản

Giữ cosine 0,8 và 0,4. Tính xác suất cặp đúng với nhiệt độ 1 rồi so với ô 1.

```python
temperature = 1
# TODO: tính lại xác suất cặp dương
```

### Bài 2 – Trung bình

Với Digits thật của ô 2, so ba encoder khi chỉ có 5 nhãn mỗi lớp. Giữ đúng split và so với 10 nhãn. [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
budget = 5
# TODO: lấy từng lớp 5 ảnh và chạy lại đầu dò
```

### Bài 3 – Thử thách

So hai mức che và hai phép tăng cường. Tiêu chí gồm ít nhất hai seed, cùng thử nghiệm probe và một phân tích ảnh sai.

```python
conditions = []
# TODO: tiền huấn luyện các cấu hình và chấm cùng probe
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Cặp dương lấy thế nào? | Hai biến thể từ cùng ảnh. |
| τ nhỏ ảnh hưởng gì? | Logit chênh nhau rõ hơn sau chia. |
| MSE chấm pixel nào? | Vùng bị che. |
| Linear probe giữ gì cố định? | Encoder. |
| Tập test dùng lúc pretrain không? | Giữ hoàn toàn ngoài bước học. |

## Đọc thêm và câu hỏi chuyển bài

Nếu ghép ảnh với câu mô tả thay cho hai biến thể ảnh, ta có thể dùng chữ để tìm ảnh không? [CLIP và nhận dạng theo văn bản](bai_cv6.03_clip_nhan_dang_van_ban.md).

## 🔒 Đáp án và lời giải

### Đáp án trắc nghiệm

1. **A**. Tín hiệu được dựng từ dữ liệu. B và D không phải mục tiêu, C gây rò rỉ.
2. **B**. Cặp dương chung ảnh gốc. A nhầm quy tắc, C và D bỏ tín hiệu.
3. **C**. Đầu dò được fit trên đặc trưng cố định. A tinh chỉnh, B và D khác vai trò.
4. **D**. Mục tiêu ở phần đã ẩn. A, B, C sai vùng hoặc sai tập.
5. **A**. Chia 0,8 cho 0,2. B nhân, C cộng, D trừ.
6. **B**. Cùng thứ tự batch nên ghép đường chéo. A, C, D không theo ID nguồn.
7. **C**. Trung bình của 0,04 và 0,01. A là tổng, B bỏ một điểm, D là MAE.
8. **D**. 10×10=100. A tính một lớp, B và C là cỡ các split.
9. **A**. Cặp âm theo ID có thể chung nghĩa lớp. Ba phương án kia bỏ khác biệt giữa ID và lớp.
10. **B**. Hai mục tiêu khác nhau. A, C, D đều cần bằng chứng.

### Lời giải thực hành

#### Bài 1 – Cơ bản

Nhiệt độ lớn hơn cho phân bố phẳng hơn. Xác suất gần 0,599.

```python
scores = [0.8 / temperature, 0.4 / temperature]
print(round(exp(scores[0]) / sum(map(exp, scores)), 3))
```

#### Bài 2 – Trung bình

Thay giới hạn 10 bằng budget trong biến labeled của ô 4. Không gọi lại pretrain. Báo bảng accuracy theo encoder và số nhãn.

#### Bài 3 – Thử thách

Giữ encoder, số lượt và giới hạn nhãn không đổi. Chọn tham số trên tập validation riêng. Chỉ chấm test sau khi chốt cấu hình.
