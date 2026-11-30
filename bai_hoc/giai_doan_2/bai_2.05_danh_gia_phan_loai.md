# Bài 2.5 – Đánh giá phân loại: Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC

> **Giai đoạn 2 – Machine Learning cổ điển** · Thời lượng: 2 buổi · Hình thức mở đầu: *Câu chuyện*

## 🎯 Sau bài này bạn sẽ

- Đọc thành thạo **Confusion Matrix**, biết 4 loại đúng/sai.
- Hiểu vì sao **Accuracy có thể lừa bạn**.
- Tính tay và chọn đúng giữa **Precision, Recall, F1** theo bài toán kinh doanh.
- Biết **dịch ngưỡng** quyết định để cân bằng các loại lỗi theo **chi phí thật**.
- Đọc **đường ROC** và **AUC**: đánh giá mô hình không phụ thuộc ngưỡng.

**Chia buổi:**
- **Buổi 1:** Mục 1 → 5 (confusion matrix, accuracy, precision, recall, F1).
- **Buổi 2:** Mục 6 → 10 (ngưỡng, chi phí, ROC-AUC, bài tập).

---

## 1. Câu chuyện: Hệ thống báo trộm "chính xác 99,9%"

Một công ty bán hệ thống camera báo trộm quảng cáo: *"Độ chính xác 99,9%!"*

Bạn lắp thử. Một năm có 10.000 lần có người đi qua cửa nhà bạn, trong đó có **10 lần là trộm thật**. Bạn phát hiện hệ thống **không bao giờ báo động**, kể cả 10 lần có trộm.

Độ chính xác? (10.000 − 10) / 10.000 = **99,9%**. Công ty không nói dối!

Một hệ thống **không làm gì cả** vẫn đạt 99,9%. Vì trộm quá hiếm (giống bệnh hiếm ở bài 1.10), "luôn nói không có trộm" gần như luôn đúng. Đây gọi là **nghịch lý độ chính xác (accuracy paradox)**.

Với bài toán chấm điểm tín dụng (30% vỡ nợ), ngân hàng cần những con số **không bị lừa** như vậy. Bài này trang bị cho bạn chúng.

---

## 2. Chuẩn bị mô hình và chia dữ liệu

German Credit có 1.000 dòng, lấy từ OpenML bản 1. Chạy các ô thực hành theo thứ tự. Kết quả mẫu dùng scikit-learn 1.7.2. Giữ riêng 20% làm test, chia phần còn lại thành 600 mẫu train và 200 mẫu validation. Validation là tập để so ngưỡng. Dùng train để học cách mã hóa, chuẩn hóa và huấn luyện Logistic Regression.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

credit = fetch_openml("credit-g", version=1, as_frame=True).frame
cot_so = ["duration", "credit_amount", "age"]
X = credit[cot_so + ["checking_status"]]
y = (credit["class"] == "bad").astype(int)

# Giữ tỉ lệ vỡ nợ ở cả ba tập.
X_dev, Xte, y_dev, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
Xtr, Xval, ytr, yval = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
)
tien_xu_ly = ColumnTransformer([
    ("so", StandardScaler(), cot_so),
    ("chu", OneHotEncoder(handle_unknown="ignore"), ["checking_status"]),
])
mh = make_pipeline(tien_xu_ly, LogisticRegression()).fit(Xtr, ytr)
p = mh.predict_proba(Xval)[:, 1]
du_doan = (p >= 0.5).astype(int)
print(yval.value_counts().to_dict())
```

**Kết quả mẫu:**

```text
{0: 140, 1: 60}
```

---

## 3. Confusion Matrix (Ma trận nhầm lẫn)

### 3.1. Khái niệm

- **Định nghĩa:** Bảng đếm có bao nhiêu mẫu rơi vào mỗi cặp (nhãn thật, nhãn dự đoán).
- **Ví dụ đời thực:** Bảng tổng kết sau một mùa kiểm tra an ninh sân bay: bắt đúng bao nhiêu người mang đồ cấm, chặn nhầm bao nhiêu người vô tội...

```text
                         DỰ ĐOÁN
                    Âm (0)         Dương (1)
             ┌───────────────┬───────────────┐
  THẬT  Âm   │      TN       │      FP       │
        (0)  │ True Negative │ False Positive│
             │ Đúng: trả tốt │ Báo nhầm      │
             │ → cho vay     │ (Lỗi loại I)  │
             ├───────────────┼───────────────┤
        Dương│      FN       │      TP       │
        (1)  │ False Negative│ True Positive │
             │ Bỏ lọt        │ Bắt đúng      │
             │ (Lỗi loại II) │ kẻ vỡ nợ      │
             └───────────────┴───────────────┘
```

**Mẹo nhớ tên:** chữ thứ hai (Positive/Negative) là **mô hình nói gì**. Chữ thứ nhất (True/False) là **mô hình nói đúng hay sai**.
- **FP** = mô hình nói **Dương**, và nói **Sai** → khách tốt bị từ chối oan.
- **FN** = mô hình nói **Âm**, và nói **Sai** → kẻ vỡ nợ lọt lưới.

### 3.2. Code

```python
from sklearn.metrics import confusion_matrix

print(confusion_matrix(yval, du_doan))                 # hàng: thật; cột: dự đoán
tn, fp, fn, tp = confusion_matrix(yval, du_doan).ravel()   # ravel: dàn thành 4 số
print(tn, fp, fn, tp)
```

**Kết quả mẫu:**

```text
[[122  18]
 [ 46  14]]
122 18 46 14
```

**Đọc:** Trong 60 khách thật sự vỡ nợ, mô hình chỉ bắt được **14**, để lọt **46**. Trong 140 khách tốt, từ chối nhầm 18.

---

## 4. Accuracy và nghịch lý

```text
               TP + TN
  Accuracy = ───────────    = tỉ lệ đoán đúng trên tổng số
              tổng số
```

**Tính:** (14 + 122) / 200 = 136 / 200 = **0,68**.

So với mốc "luôn đoán trả tốt":

```python
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score

moc = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)   # luôn đoán lớp phổ biến nhất
d_moc = moc.predict(Xval)
print(accuracy_score(yval, d_moc), recall_score(yval, d_moc),
      precision_score(yval, d_moc, zero_division=0))   # zero_division=0: tránh cảnh báo chia cho 0
```

**Kết quả mẫu:**

```text
0.7 0.0 0.0
```

Mốc "không làm gì" đạt **70%**, cao hơn mô hình 2 điểm phần trăm, trong khi **không bắt được ai** (recall = 0). Accuracy **không phù hợp** khi các lớp mất cân bằng. Ta cần thước đo nhìn riêng vào lớp dương.

---

## 5. Precision, Recall, F1

### 5.1. Precision (Độ chính xác của dự đoán dương)

- **Câu hỏi:** "Trong những người **mô hình báo** là vỡ nợ, bao nhiêu % **thật sự** vỡ nợ?"
- **Ví dụ đời thực:** Bộ lọc spam: trong những email bị đưa vào thư mục Spam, bao nhiêu % thật là spam? Precision thấp = **email quan trọng bị chôn oan** trong Spam.

```text
                 TP
  Precision = ─────────
               TP + FP
```

**Tính:** 14 / (14 + 18) = 14 / 32 ≈ **0,438**.

### 5.2. Recall (Độ phủ / Độ nhạy)

- **Câu hỏi:** "Trong những người **thật sự** vỡ nợ, mô hình **bắt được** bao nhiêu %?"
- **Ví dụ đời thực:** Xét nghiệm ung thư: trong những người có bệnh, xét nghiệm phát hiện được bao nhiêu %? Recall thấp = **bỏ sót người bệnh**.

```text
               TP
  Recall = ─────────
             TP + FN
```

**Tính:** 14 / (14 + 46) = 14 / 60 ≈ **0,233**.

```text
  Precision nhìn vào CỘT "dự đoán Dương"     Recall nhìn vào HÀNG "thật Dương"
           ┌─────┬─────┐                          ┌─────┬─────┐
           │ TN  │ FP ◄┼── Precision = TP/(TP+FP) │ TN  │ FP  │
           ├─────┼─────┤                          ├─────┼─────┤
           │ FN  │ TP ◄┼                          │ FN ◄┼─TP ◄┼── Recall = TP/(TP+FN)
           └─────┴─────┘                          └─────┴─────┘
```

### 5.3. F1-score

- **Định nghĩa:** Trung bình **điều hòa** của Precision và Recall. Cao khi **cả hai** cùng cao.

```text
            2 × Precision × Recall
  F1 = ────────────────────────────
           Precision + Recall
```

**Tính:** 2 × 14 / (2 × 14 + 18 + 46) = 28 / 92 ≈ **0,304**.

**Vì sao không dùng trung bình cộng?** Precision = 1, Recall = 0 (bắt 1 người đúng, bỏ sót tất cả còn lại) → trung bình cộng = 0,5, nghe ổn. F1 = 0: phản ánh đúng là mô hình **vô dụng**. Trung bình điều hòa bị kéo về phía số **nhỏ hơn**.

### 5.4. Code

```python
from sklearn.metrics import f1_score, classification_report

print(accuracy_score(yval, du_doan), round(precision_score(yval, du_doan), 3),
      round(recall_score(yval, du_doan), 3), round(f1_score(yval, du_doan), 3))
print(classification_report(yval, du_doan, target_names=["Trả tốt", "Vỡ nợ"]))
```

**Kết quả mẫu:**

```text
0.68 0.438 0.233 0.304
              precision    recall  f1-score   support

     Trả tốt       0.73      0.87      0.79       140
       Vỡ nợ       0.44      0.23      0.30        60

    accuracy                           0.68       200
   macro avg       0.58      0.55      0.55       200
weighted avg       0.64      0.68      0.65       200
```

**Đọc `classification_report`:**
- Mỗi lớp có precision, recall, F1 **riêng**. `support` = số mẫu thật của lớp đó.
- **macro avg**: trung bình cộng các lớp, coi lớp nào cũng quan trọng như nhau.
- **weighted avg**: trung bình có trọng số theo `support`, bị lớp đông áp đảo.
- Mô hình giỏi nhận ra người **trả tốt** (recall 0,87) nhưng rất kém nhận ra người **vỡ nợ** (recall 0,23). Với ngân hàng, đó là ngược với điều họ cần!

### 5.5. Precision hay Recall? Phụ thuộc chi phí lỗi

| Bài toán | Lỗi nào đắt hơn? | Ưu tiên |
|---|---|---|
| Sàng lọc ung thư | Bỏ sót người bệnh (FN) | **Recall** |
| Phát hiện gian lận thẻ | Bỏ lọt gian lận (FN) | **Recall** (rồi người thật kiểm tra lại) |
| Lọc spam | Chôn nhầm email quan trọng (FP) | **Precision** |
| Gợi ý video "chắc chắn bạn thích" | Gợi ý sai làm người dùng chán (FP) | **Precision** |
| Chấm điểm tín dụng | Cho kẻ vỡ nợ vay (FN) **thường đắt hơn** từ chối nhầm (FP) | Cân bằng theo chi phí (mục 7) |

---

## 6. Ngưỡng quyết định: không phải lúc nào cũng là 0,5

Mô hình cho ra **xác suất**. Ngưỡng 0,5 chỉ là **mặc định**, không phải luật. Hạ ngưỡng có thể làm số lượt báo vỡ nợ tăng. Recall không giảm, còn precision phụ thuộc vào nhãn của các mẫu mới được báo dương. Bảng dưới đây dùng validation.

```python
ket_qua = []
for t in [0.2, 0.3, 0.4, 0.5, 0.6]:
    d = (p >= t).astype(int)                                   # quyết định theo ngưỡng t
    tn, fp, fn, tp = confusion_matrix(yval, d).ravel()
    ket_qua.append((t, fn, fp))
    print(f"Ngưỡng {t}: TP={tp:>2} FP={fp:>2} FN={fn:>2} TN={tn:>3} | "
          f"Precision={precision_score(yval, d):.2f} Recall={recall_score(yval, d):.2f} "
          f"F1={f1_score(yval, d):.2f} | Chi phí={5 * fn + fp}")
```

**Kết quả mẫu:**

```text
Ngưỡng 0.2: TP=53 FP=78 FN= 7 TN= 62 | Precision=0.40 Recall=0.88 F1=0.55 | Chi phí=113
Ngưỡng 0.3: TP=39 FP=62 FN=21 TN= 78 | Precision=0.39 Recall=0.65 F1=0.48 | Chi phí=167
Ngưỡng 0.4: TP=30 FP=40 FN=30 TN=100 | Precision=0.43 Recall=0.50 F1=0.46 | Chi phí=190
Ngưỡng 0.5: TP=14 FP=18 FN=46 TN=122 | Precision=0.44 Recall=0.23 F1=0.30 | Chi phí=248
Ngưỡng 0.6: TP= 7 FP= 2 FN=53 TN=138 | Precision=0.78 Recall=0.12 F1=0.20 | Chi phí=267
```

```text
 ngưỡng thấp ◄──────────────────────────────► ngưỡng cao
 "Nghi ngờ tất cả"                             "Chỉ báo khi rất chắc"
 Nhiều lượt được báo dương hơn                Ít lượt được báo dương hơn
 Có thể bắt thêm ca dương, kèm báo nhầm       Có thể bớt báo nhầm, kèm bỏ sót
```

Trong bảng, hãy đối chiếu số bỏ lọt (FN) với số báo nhầm (FP) khi hạ ngưỡng. Các xác suất `p` giữ nguyên trong cả năm lần tính.

---

## 7. Chọn ngưỡng theo chi phí

Ma trận chi phí German Credit quy ước mỗi ca bỏ sót vỡ nợ (FN) tốn 5 điểm và mỗi ca từ chối nhầm (FP) tốn 1 điểm. Ví dụ, 2 FN và 3 FP tốn `5 × 2 + 3 = 13` điểm.

### 7.1. Tìm lỗi trong code

Một bạn thử các ngưỡng bằng xác suất trên test rồi chọn ngưỡng làm chi phí nhỏ nhất.

```python
# Đoạn có lỗi để đọc và phân tích.
p_test = mh.predict_proba(Xte)[:, 1]
chi_phi_test = {}
for t in [0.2, 0.3, 0.4, 0.5, 0.6]:
    tn, fp, fn, tp = confusion_matrix(yte, p_test >= t).ravel()
    chi_phi_test[t] = 5 * fn + fp
t_chon = min(chi_phi_test, key=chi_phi_test.get)
print(t_chon, chi_phi_test[t_chon])
```

Dòng nào biến test thành dữ liệu phát triển? Vì sao chi phí in ra có thể lạc quan? Lời giải ở cuối bài.

### 7.2. Chốt ngưỡng rồi đánh giá

Chạy sau mục 6. Chọn ngưỡng từ `ket_qua` trên validation. Nếu hòa chi phí, chọn ngưỡng thấp hơn theo quy tắc đã đặt trước. Giữ nguyên mô hình đã fit trên train và ngưỡng đã chốt khi mở test.

```python
t_chon, fn_val, fp_val = min(
    ket_qua, key=lambda hang: (5 * hang[1] + hang[2], hang[0])
)
print(f"Validation: ngưỡng {t_chon:.2f}, chi phí {5 * fn_val + fp_val}")

# Báo cáo cuối với đúng ngưỡng đã chốt.
p_test = mh.predict_proba(Xte)[:, 1]
d_test = p_test >= t_chon
tn, fp, fn, tp = confusion_matrix(yte, d_test).ravel()
print(f"Test: TN={tn}, FP={fp}, FN={fn}, TP={tp}, chi phí={5 * fn + fp}")
```

**Kết quả mẫu**

```text
Validation: ngưỡng 0.20, chi phí 113
Test: TN=66, FP=74, FN=7, TP=53, chi phí=109
```

Giá trị trên test là phép đo cho quy tắc đã chốt. Nếu muốn tận dụng nhiều dữ liệu hơn để chọn ngưỡng, xem dự đoán ngoài fold ở Project 2.19. Mỗi mẫu nhận xác suất từ một mô hình được fit trên các fold còn lại. [Tài liệu chọn ngưỡng của scikit-learn](https://scikit-learn.org/stable/modules/classification_threshold.html)

---

## 8. ROC và AUC: đánh giá không phụ thuộc ngưỡng

### 8.1. ROC curve (Đường cong ROC)

- **Định nghĩa:** Vẽ **mọi ngưỡng** có thể lên một biểu đồ:
  - Trục y: **TPR – True Positive Rate** = Recall = TP / (TP + FN).
  - Trục x: **FPR – False Positive Rate** = FP / (FP + TN): tỉ lệ khách tốt bị báo nhầm.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, nguong = roc_curve(yval, p)         # tính TPR, FPR tại mọi ngưỡng
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, label=f"Logistic (AUC = {roc_auc_score(yval, p):.3f})")
ax.plot([0, 1], [0, 1], "--", label="Đoán ngẫu nhiên (AUC = 0.5)")
ax.set_xlabel("FPR (tỉ lệ khách tốt bị báo nhầm)")
ax.set_ylabel("TPR = Recall (tỉ lệ kẻ vỡ nợ bị bắt)")
ax.legend(); plt.show()
print(round(roc_auc_score(yval, p), 3))
```

**Kết quả mẫu:**

```text
0.685
```

**Bạn sẽ thấy:** đường cong validation màu xanh vồng lên phía **góc trên bên trái**, nằm trên đường chéo nét đứt. Ở điểm có FPR xấp xỉ 0,19, đường ROC đạt TPR khoảng 0,33, tức báo nhầm khoảng 19% khách tốt và bắt được khoảng 33% số ca vỡ nợ.

```text
 TPR ▲
  1  ┤       ___________●  ← mô hình hoàn hảo đi qua góc (0, 1)
     │     ╱‾
     │   ╱    ← mô hình tốt: càng vồng lên trên-trái càng tốt
     │  │    ╱
     │ │   ╱  ← đường chéo: đoán ngẫu nhiên
     │╱  ╱
  0  ┼──────────────► FPR
     0              1
```

### 8.2. AUC – Area Under the Curve (Diện tích dưới đường cong)

- **Định nghĩa:** Diện tích dưới đường ROC, từ 0 đến 1. Hoàn hảo = 1, đoán ngẫu nhiên = 0,5.
- **Ý nghĩa dễ hiểu nhất:** Chọn ngẫu nhiên **một khách vỡ nợ** và **một khách tốt**. AUC = xác suất mô hình cho **khách vỡ nợ điểm rủi ro cao hơn**, với hai điểm bằng nhau tính nửa điểm.

Kiểm chứng ý nghĩa đó bằng cách so **mọi cặp**:

```python
p_vo_no = p[yval.values == 1]          # điểm rủi ro của 60 khách vỡ nợ
p_tot = p[yval.values == 0]            # điểm rủi ro của 140 khách tốt
# So mọi cặp (60 × 140 = 8.400 cặp): khách vỡ nợ có điểm cao hơn không?
chenh_diem = p_vo_no[:, None] - p_tot[None, :]  # Mọi cặp.
diem_cap = (chenh_diem > 0) + 0.5 * (chenh_diem == 0)
print(round(diem_cap.mean(), 3))
```

**Kết quả mẫu:**

```text
0.685
```

Khớp chính xác với AUC. Điểm xếp hạng trung bình qua mọi cặp là 0,685, tính cả quy tắc cho điểm bằng nhau.

| AUC | Đánh giá (tham khảo) |
|---|---|
| 0,5 | Không hơn tung đồng xu |
| 0,7 – 0,8 | Chấp nhận được |
| 0,8 – 0,9 | Tốt |
| > 0,9 | Rất tốt (hoặc nghi rò rỉ dữ liệu!) |

**Khi nào dùng AUC?** Khi muốn so sánh các mô hình **trước khi** chọn ngưỡng, hoặc khi ngưỡng sẽ thay đổi theo chính sách. Ngân hàng rất hay dùng AUC (và chỉ số Gini = 2 × AUC − 1).

> Khi lớp dương **cực hiếm** (gian lận 0,1%), ROC-AUC có thể trông đẹp một cách dễ dãi. Khi đó nên xem thêm **đường Precision-Recall** (`precision_recall_curve`, `average_precision_score`).

---

## 9. Tổng hợp: chọn chỉ số nào?

| Tình huống | Chỉ số |
|---|---|
| Lớp cân bằng, mọi lỗi như nhau | Accuracy |
| Lớp mất cân bằng, cần một con số chung | F1, AUC |
| Bỏ sót rất đắt (bệnh, gian lận) | Recall (kèm precision tối thiểu) |
| Báo nhầm rất đắt (spam, kiện tụng) | Precision (kèm recall tối thiểu) |
| So sánh mô hình không phụ thuộc ngưỡng | ROC-AUC |
| Biết chi phí từng loại lỗi | **Tổng chi phí** (tốt nhất!) |

---

## 10. Bài tập

1. **Tính tay.** 10 bệnh nhân. Nhãn thật: `[1,1,1,1,0,0,0,0,0,0]`. Dự đoán: `[1,1,1,0,1,1,0,0,0,0]`. Lập confusion matrix, tính Accuracy, Precision, Recall, F1. Kiểm tra bằng sklearn.
2. Một mô hình phát hiện gian lận có Precision = 0,9, Recall = 0,1. Mô tả bằng lời nó hoạt động thế nào. Có tốt không?
3. Nếu chi phí FN **bằng 1,5 lần** chi phí FP, ngưỡng nào trong bảng mục 6 tốt nhất?
4. Vì sao AUC không thay đổi khi bạn đổi ngưỡng từ 0,5 sang 0,3?
5. Giải thích lỗi trong mục 7.1. Bạn chỉnh đoạn code thế nào?

### Đáp án

> Mẹo Notion: chọn tiêu đề "Đáp án" → `Turn into → Toggle heading 3`.

1. TP = 3, FN = 1, FP = 2, TN = 4. Accuracy = 7/10 = **0,7**. Precision = 3/5 = **0,6**. Recall = 3/4 = **0,75**. F1 = 2 × 0,6 × 0,75 / 1,35 ≈ **0,667**.
```python
ty = [1,1,1,1,0,0,0,0,0,0]; dd = [1,1,1,0,1,1,0,0,0,0]
print(confusion_matrix(ty, dd))                     # [[4 2] [1 3]]
print(precision_score(ty, dd), recall_score(ty, dd), round(f1_score(ty, dd), 3))   # 0.6 0.75 0.667
```
2. Khi nó báo gian lận thì 90% là đúng (rất ít báo nhầm), nhưng nó **chỉ bắt được 10%** số vụ gian lận, để lọt 90%. Với ngân hàng, đây là mô hình **rất tệ**: quá rụt rè. Nên hạ ngưỡng để tăng recall.
3. Chi phí = 1,5 × FN + FP. Với các ngưỡng 0,2 đến 0,6 theo thứ tự bảng, chi phí lần lượt là 88,5, 93,5, 85, 87 và 81,5. Ngưỡng **0,6** có chi phí thấp nhất (81,5). Tính lại trên validation khi tỉ lệ chi phí thay đổi.
4. AUC được tính từ **mọi ngưỡng cùng lúc** (cả đường cong). Nó chỉ phụ thuộc vào cách mô hình **xếp hạng** các khách, không phụ thuộc ngưỡng bạn chọn để ra quyết định.
5. Vòng lặp đọc nhãn `yte` và lệnh `min` dùng những chi phí đó để chọn ngưỡng. Báo cáo lại chi phí nhỏ nhất trên chính test có thể đánh giá quá cao chất lượng. Mục 7.2 chọn ngưỡng bằng validation rồi chỉ áp dụng một ngưỡng đã chốt lên test.

---

## 11. Flashcard

| Mặt trước | Mặt sau |
|---|---|
| FP và FN là gì? | FP: báo dương nhưng sai (báo nhầm). FN: báo âm nhưng sai (bỏ lọt). |
| Accuracy paradox? | Lớp mất cân bằng: đoán toàn lớp đông vẫn được accuracy cao. |
| Công thức Precision? | TP / (TP + FP): trong các báo dương, bao nhiêu đúng. |
| Công thức Recall? | TP / (TP + FN): trong các dương thật, bắt được bao nhiêu. |
| F1 là gì? | Trung bình điều hòa của Precision và Recall. |
| Hạ ngưỡng thì sao? | Recall không giảm. Precision có thể tăng hoặc giảm. |
| Chọn ngưỡng dựa vào đâu? | Chi phí thật của từng loại lỗi (quyết định kinh doanh). |
| ROC vẽ gì? | TPR (recall) theo FPR ở mọi ngưỡng. |
| AUC = 0,8 nghĩa là? | Một cặp (dương, âm) đạt trung bình 0,8 điểm. Đúng thứ tự được 1 điểm, hòa được nửa điểm. |
| Chọn ngưỡng trên tập nào? | Validation (hoặc cross-validation), không phải test. |

**Bài tiếp theo:** 2.6 – Bias–Variance, Overfitting/Underfitting, Regularization L1/L2.
