# Bài CV2.9 – Đánh giá theo lớp và độ tin cậy

## Sau bài này bạn có thể

- Đọc precision, recall và macro-F1 khi các lớp có độ khó khác nhau.
- Vẽ biểu đồ hiệu chuẩn từ xác suất lớp dự đoán.
- Chọn nhiệt độ trên tập hiệu chuẩn và báo riêng kết quả trên nhóm ảnh khó.

## Ôn nhanh

Ôn precision, recall và F1 ở 2.5, logits ở CV2.7 và cách giữ riêng dữ liệu ở CV2.8. Buổi 1 đọc lỗi theo lớp. Buổi 2 hiệu chuẩn và kiểm tra nhóm ảnh khó.

## Hai con số cùng mức accuracy

Hai bộ phân loại đều đoán đúng 90% ảnh. Bộ thứ nhất báo 90% tự tin cho đa số ảnh. Bộ thứ hai luôn báo gần 100%, kể cả trên những ảnh nó đoán sai. Nếu dùng mức tự tin để chọn ảnh nào cần người kiểm tra, hai hệ thống sẽ xử lý rất khác.

## Trực giác

Hãy gom các dự đoán có độ tự tin tương tự. Trong một nhóm mà hệ thống thường báo khoảng 80%, ta mong khoảng tám trên mười dự đoán đúng. Nhóm ảnh khó có thể khác với toàn bộ tập nên cần mở báo cáo riêng.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Support (số mẫu thật) | Số ảnh thực sự thuộc lớp. Recall 50% trên 2 ảnh tương ứng đúng một ảnh. |
| Macro-F1 (F1 trung bình đều theo lớp) | Tính F1 riêng từng lớp rồi lấy trung bình. Lớp nhỏ có đóng góp ngang lớp lớn. |
| Confidence (độ tự tin) | Trong bài là xác suất lớn nhất cho từng ảnh. Vector [0,2; 0,8] có confidence 0,8. |
| Reliability diagram (biểu đồ hiệu chuẩn) | So confidence trung bình và tỉ lệ đúng trong mỗi khoảng. Đường chéo là mức khớp lý tưởng. |
| Temperature scaling (hiệu chuẩn theo nhiệt độ) | Chia logits cho một số dương đã chọn trên tập riêng rồi mới softmax. |
| Expected calibration error (sai số hiệu chuẩn ước lượng, ECE) | Trung bình có trọng số của độ lệch giữa mức tự tin và tỉ lệ đúng ở các khoảng. |

### Đọc lỗi theo lớp

Với một lớp, TP là số đoán đúng vào lớp, FP là số ảnh lớp khác bị đoán vào lớp, FN là ảnh của lớp bị bỏ sót. F1 bằng `2*TP/(2*TP + FP + FN)`. Ví dụ TP = 2, FP = 1, FN = 1 thì F1 = 4/6 ≈ 0,67. Nếu F1 hai lớp lần lượt là 0,8 và 0,4, macro-F1 bằng 0,6. Các tỉ lệ không đơn vị. Báo số mẫu và đưa quy ước cho F1 không xác định. Mã dùng 0 khi mẫu số bằng 0 và vẫn báo số mẫu để người đọc phát hiện lớp thiếu.

### Hiệu chuẩn trên tập giữ riêng

Với khoảng `b`, gọi `n_b` là số ảnh, `c_b` là confidence trung bình, `a_b` là tỉ lệ đúng. `ECE = sum(n_b * abs(a_b - c_b)) / N` với `N` là tổng số ảnh. Nếu hai nhóm có 2 và 3 ảnh, độ lệch 0,2 và 0,1, ECE bằng `(2*0,2 + 3*0,1)/5 = 0,14`. Số này thay đổi theo cách chia khoảng và do dao động mẫu.

Với nhiệt độ `T > 0`, chia mọi logit cho `T`. Nếu hai logits là `[0, ln(9)]` và `T=2`, xác suất lớp thắng đổi từ 0,9 xuống 0,75. Thứ tự lớp giữ nguyên. Chọn `T` bằng negative log-likelihood (log-loss, trung bình của `-ln(p_true)`, với `p_true` là xác suất lớp thật). Nếu xác suất lớp thật là 0,5 và 0,25, log-loss trung bình khoảng 1,04. Sau khi chốt, tính cả log-loss và ECE trên test. Mỗi số đo trả lời một câu hỏi và test có thể không cải thiện.

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Chạy riêng ô này nếu thiếu thư viện.

```python
%pip install numpy scikit-learn matplotlib
```

### Ô 1 – Chốt ba tập và huấn luyện mô hình nhỏ

Dùng Digits 8 × 8, seed 29. Hồi quy logistic tận dụng thời gian để tập trung vào đánh giá.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

digits = load_digits()
x, y = digits.data / 16, digits.target
ids = np.arange(len(y))
train, held = train_test_split(
    ids, test_size=.40, stratify=y, random_state=29
)
cal, test = train_test_split(
    held, test_size=.50, stratify=y[held], random_state=29
)
net = LogisticRegression(max_iter=400, random_state=29)
net.fit(x[train], y[train])
# Cột i biểu diễn lớp i trong các phép tính xác suất bên dưới.
assert np.array_equal(net.classes_, np.arange(10))
cal_z = net.decision_function(x[cal])
test_z = net.decision_function(x[test])
test_pred = net.predict(x[test])
print(len(train), len(cal), len(test), test_z.shape)
```

```text
1078 359 360 (360, 10)
```

### Ô 2 – Chọn nhiệt độ bằng log-loss ở tập hiệu chuẩn

Sau Ô 1. Lưới nhiệt độ đã chốt, có T = 1 làm mốc. Trừ max theo hàng trước khi lấy mũ để ổn định tính toán.

```python
def probabilities(logits, temperature):
    z = logits / temperature
    power = np.exp(z - z.max(axis=1, keepdims=True))
    return power / power.sum(axis=1, keepdims=True)

def log_loss_for(prob, target):
    true_prob = prob[np.arange(len(target)), target]
    return float(-np.log(np.clip(true_prob, 1e-12, 1)).mean())

grid = (.5, .75, 1., 1.25, 1.5, 2.)
temperature = min(
    grid, key=lambda t: log_loss_for(probabilities(cal_z, t), y[cal])
)
base_p = probabilities(test_z, 1.)
new_p = probabilities(test_z, temperature)
assert np.array_equal(base_p.argmax(1), new_p.argmax(1))
print("Nhiệt độ đã chốt", temperature)
print(classification_report(y[test], test_pred, zero_division=0))
```

Lần chạy mẫu chọn `T = 0.5`. Macro-F1 trên test là 0,975 trước và sau hiệu chuẩn vì lớp dự đoán giữ nguyên.

### Ô 3 – Vẽ biểu đồ hiệu chuẩn trên test

Sau Ô 2. Chia [0, 1] làm 5 khoảng bằng nhau. Điểm ở đúng 1 vào khoảng cuối. Điểm vẽ lớn hơn nếu khoảng có nhiều ảnh.

```python
def reliability(prob, target, bins=5):
    confidence = prob.max(axis=1)
    correct = prob.argmax(axis=1) == target
    bucket = np.minimum((confidence * bins).astype(int), bins - 1)
    points = []
    for i in range(bins):
        mask = bucket == i
        if mask.any():
            points.append((confidence[mask].mean(), correct[mask].mean(),
                           int(mask.sum())))
    return np.array(points)

plt.plot([0, 1], [0, 1], "--", color="gray")
for label, prob in (("Gốc", base_p), ("Hiệu chuẩn", new_p)):
    confidence, accuracy, count = reliability(prob, y[test]).T
    ece = np.average(np.abs(confidence - accuracy), weights=count)
    plt.scatter(confidence, accuracy, s=15 + count, label=label, alpha=.65)
    print(label, f"log-loss {log_loss_for(prob, y[test]):.3f}",
          f"ECE {ece:.3f}")
plt.xlabel("Độ tự tin trung bình")
plt.ylabel("Tỉ lệ dự đoán đúng")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.show()
```

```text
Gốc log-loss 0.144 ECE 0.074
Hiệu chuẩn log-loss 0.087 ECE 0.005
```

### Ô 4 – Kiểm tra nhóm nét ít mực

Sau Ô 2. Chốt ngưỡng theo phân vị 25 của tổng cường độ train. So hai nhóm trên test, kèm mẫu số. Đây là một đại diện đơn giản cho độ đậm. Ít nét và nét mờ đều có thể làm tổng giảm.

```python
cutoff = np.quantile(x[train].sum(axis=1), .25)
faint = x[test].sum(axis=1) <= cutoff
for label, mask in (("Ít mực", faint), ("Còn lại", ~faint)):
    if not mask.any():
        continue
    actual = y[test][mask]
    predicted = test_pred[mask]
    score = f1_score(actual, predicted, labels=np.arange(10),
                     average="macro", zero_division=0)
    print(label, int(mask.sum()), f"macro-F1 {score:.3f}",
          np.bincount(actual, minlength=10))
```

```text
Ít mực 84 macro-F1 0.968 [ 5 11 10 10  8  8 12  7  5  8]
Còn lại 276 macro-F1 0.978 [30 26 25 27 28 29 24 29 30 28]
```

## Phân tích lỗi

- **Nhóm điểm rất cao chỉ có vài ảnh.** Đọc support theo lớp, số ảnh từng khoảng và gộp khoảng nếu cần.
- **Biểu đồ test đẹp vì đã chọn nhiệt độ trên test.** Chọn nhiệt độ trên cal. Giữ test để báo kết quả cuối.
- **ECE giảm nên kết luận nhận dạng đúng hơn.** Kiểm tra argmax và macro-F1. Chia logits cho nhiệt độ dương giữ nguyên lớp thắng.
- **Nhóm khó khác nhiều về phân bố lớp.** In support từng lớp theo nhóm rồi mở ảnh lỗi để tránh quy hết chênh lệch cho độ đậm.

## Ứng dụng thực tế

- Đọc biểu mẫu chuyển dự đoán kém tự tin cho người rà.
- Kiểm định sản phẩm báo recall riêng cho loại lỗi hiếm.
- Nhận diện tài liệu so hiệu chuẩn trên từng điều kiện quét.

## Tóm tắt

- Macro-F1 cân bằng đóng góp giữa lớp và cần đọc cùng support.
- Biểu đồ hiệu chuẩn so mức tự tin và tỉ lệ đúng theo khoảng.
- Chọn nhiệt độ trên tập riêng, đo lại test và nhóm khó.

```text
Train → logits → chọn T ở cal → test theo lớp, theo khoảng và theo nhóm
```

## Trắc nghiệm

1. (Hiểu) Macro-F1 tính thế nào? A. Trung bình F1 các lớp · B. Tổng FP · C. Accuracy nhân số lớp · D. Chỉ F1 lớp lớn.
2. (Hiểu) Confidence trong bài lấy gì? A. Trung bình logit · B. Xác suất lớp thắng · C. Số lớp · D. Nhiệt độ.
3. (Hiểu) Nhiệt độ được chọn trên tập nào? A. Test · B. Train sau khi xem test · C. Tập hiệu chuẩn · D. Tập ảnh tùy ý.
4. (Hiểu) Đường chéo trên biểu đồ biểu diễn gì? A. Lớp hiếm · B. Log-loss lớn · C. Kích thước tập · D. Độ tự tin bằng tỉ lệ đúng.
5. (Vận dụng) Hai lớp có F1 bằng 0,9 và 0,5. Macro-F1 bằng gì? A. 0,7 · B. 1,4 · C. 0,45 · D. 0,4.
6. (Vận dụng) Nhóm có 10 ảnh, đúng 8, confidence trung bình 0,9. Sai lệch tuyệt đối? A. 0,9 · B. 0,1 · C. 0,8 · D. 0,2.
7. (Vận dụng) Logits [1, 3] chia T=2. Lớp thắng là gì? A. Lớp 0 · B. Cả hai · C. Lớp 1 · D. Không còn dự đoán.
8. (Vận dụng) Một lớp có TP=2, FP=1, FN=1. F1 gần bao nhiêu? A. 0,25 · B. 0,50 · C. 0,75 · D. 0,67.
9. (Phân tích) ECE giảm, argmax giữ nguyên. Điều nào có thể kết luận ngay? A. Chất lượng hiệu chuẩn theo phép đo này tăng · B. Cả F1 và accuracy tăng · C. Mọi nhóm đều được lợi · D. Mọi xác suất đều giảm.
10. (Phân tích) Macro-F1 nhóm khó giảm, nhóm này chỉ có một ảnh của vài lớp. Cần gì? A. Đổi nhãn theo mô hình · B. Báo support và mở các ca lỗi · C. Xóa nhóm khỏi báo cáo · D. Chọn nhiệt độ tiếp trên test.

## Bài tập thực hành

### Cơ bản

Sau Ô 1, tính trực tiếp accuracy và macro-F1. So với hai dòng tương ứng trong báo cáo.

```python
# TODO: Tính tỉ lệ khớp và f1_score với average="macro".
```

### Trung bình

Dùng tập test Digits ở Ô 3. Vẽ hoặc tính ECE với 5 và 10 khoảng, ghi cả số ảnh từng khoảng. [Nguồn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```python
# TODO: Gọi reliability với hai lựa chọn bins.
```

### Thử thách

Định nghĩa một nhóm khó khác bằng ngưỡng lấy từ train. Báo số ảnh, macro-F1 và hai lỗi có kèm hình. Nếu nhóm thiếu hai lỗi, ghi rõ số lỗi thực tế.

```python
# TODO: Tạo nhóm rồi mở các ảnh đoán sai của nhóm.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Macro-F1 cân bằng gì? | Đóng góp của các lớp. |
| Support là gì? | Số ảnh thật thuộc lớp. |
| Chia logits cho T dương đổi argmax chứ? | Thứ tự giữ nguyên. |
| ECE phụ thuộc cách chia khoảng chứ? | Có. |
| Chọn T trên tập nào? | Tập hiệu chuẩn. |

## Đọc thêm và chuẩn bị bài sau

CV2.10 áp dụng các thước đo này khi so CNN nhỏ và transfer learning trên ảnh RGB. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)

## Đáp án và lời giải

1. **A.** Mỗi lớp đóng góp đều. B đếm lỗi, C và D bỏ cách tính F1 từng lớp.
2. **B.** Lấy xác suất lớn nhất. A chưa đổi sang xác suất, C đếm lớp, D là hệ số hiệu chuẩn.
3. **C.** Tập cal dùng chọn T. A giữ cho đánh giá, B làm lộ test, D thiếu phân vai.
4. **D.** Hai trục bằng nhau. A, B và C không phải quan hệ tọa độ này.
5. **A.** Chia tổng cho hai. B là tổng, C là tích, D là hiệu.
6. **B.** Lấy trị tuyệt đối của 0,8 trừ 0,9. A là confidence, C là tỉ lệ đúng, D là tỉ lệ sai.
7. **C.** [0,5; 1,5] giữ thứ tự. A đảo thứ tự, B và D không theo argmax.
8. **D.** 4 chia 6. A, B và C không dùng đúng tử số và mẫu số.
9. **A.** ECE đo độ lệch theo khoảng. B trái với argmax giữ nguyên, C và D thiếu bằng chứng.
10. **B.** Cần biết mẫu số trước khi diễn giải. A đổi nhãn thiếu căn cứ, C che dữ liệu, D sử dụng test sai vai.

### Lời giải thực hành

Sau các ô chính. ECE với 10 khoảng có thể khác do cách gộp điểm trong mỗi khoảng.

```python
print((test_pred == y[test]).mean())
print(f1_score(y[test], test_pred, average="macro", zero_division=0))
for bins in (5, 10):
    conf, acc, count = reliability(new_p, y[test], bins).T
    print(bins, count.astype(int), np.average(abs(acc-conf), weights=count))
```

Ví dụ chọn nhóm ảnh có nhiều cường độ ở viền phải. Ngưỡng lấy từ train. Mở tối đa hai ảnh trong nhóm bị đoán sai.

```python
edge = x.reshape(-1, 8, 8)[:, :, -2:].sum(axis=(1, 2))
limit = np.quantile(edge[train], .75)
hard = edge[test] >= limit
print(int(hard.sum()),
      f1_score(y[test][hard], test_pred[hard], labels=np.arange(10),
               average="macro", zero_division=0))
mistakes = np.flatnonzero(hard & (test_pred != y[test]))
for i in mistakes[:2]:
    plt.figure()
    plt.imshow(digits.images[test[i]], cmap="gray")
    plt.title(f"Thật {y[test[i]]}, đoán {test_pred[i]}")
    plt.axis("off")
    plt.show()
```
