# Bài NLP1.7 – Đọc lỗi phân loại và chọn ngưỡng

> **NLP1 · 1 buổi.** Đọc ma trận, đo theo lát cắt và thử một chính sách đưa mẫu đi đọc lại.

## 🎯 Sau bài này bạn có thể

- Đọc hàng, cột và F1 từng lớp từ ma trận nhầm lẫn.
- So kết quả theo nhóm có dấu, không dấu và phủ định.
- Chọn ngưỡng trên validation dựa trên chi phí và số mẫu được xử lý.
- Giữ cùng chính sách khi đánh giá lần cuối.

## 🔗 Ôn nhanh

Bài 2.4–2.5 trình bày các thước đo. NLP1.2 giữ dấu và phủ định; NLP1.6 cung cấp mô hình và dự đoán.

## 🧩 Nếu chỉ có thời gian đọc lại hai câu?

Mô hình trả nhãn và mức tin cậy cho sáu phản hồi. Nhân viên có thể đọc lại hai câu. Bạn sẽ chọn câu nào, rồi kiểm tra quy tắc chọn đó lấy đi bao nhiêu lỗi?

## 💡 Trực giác

Ma trận nhầm lẫn giống bảng ghi thư bị chuyển sai quầy. Đọc cả quầy gửi lẫn quầy nhận giúp thấy lỗi cụ thể. Khi còn ít thời gian đọc lại, ưu tiên câu mô hình ít chắc và đo xem quy tắc có giúp trong dữ liệu giữ riêng hay không.

## 📖 Từ ma trận đến quyết định

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Confusion matrix | Ma trận nhầm lẫn | Hàng là nhãn thật, cột là nhãn dự đoán trong quy ước này. | Ô tiêu cực → tích cực đếm câu chê bị đọc thành khen. |
| Support | Số mẫu thật | Số câu mang nhãn đang xét. | Lớp trung tính có 2 mẫu. |
| Slice | Nhóm con để phân tích | Tập con theo thuộc tính đã định. | Câu chứa “chưa”. |
| Decision threshold | Ngưỡng quyết định | Mức điểm tối thiểu để thực hiện một hành động. | Nhận nhãn tự động khi điểm lớn nhất ít nhất 0,7. |
| Coverage | Tỉ lệ xử lý tự động | Số mẫu nhận nhãn tự động chia tổng số mẫu. | Nhận 4 trên 6 câu thì coverage khoảng 66,7%. |

### Đọc điểm bằng tay

Xét lớp tiêu cực với $TP=1$ câu tiêu cực dự đoán đúng, $FP=1$ câu lớp khác đoán thành tiêu cực và $FN=1$ câu tiêu cực bị đoán thành lớp khác. Precision (độ chính xác trong số được dự đoán là lớp đó) là $TP/(TP+FP)=1/2$. Recall (độ bao phủ lớp thật) là $TP/(TP+FN)=1/2$. F1 (trung bình điều hòa của precision và recall) viết theo số mẫu là $2TP/(2TP+FP+FN)=2/4=0{,}5$. Các điểm không có đơn vị. Nếu F1 của ba lớp là $0{,}5$, $0{,}5$ và $1$, Macro-F1 là $(0{,}5+0{,}5+1)/3\approx0{,}667$.

Đọc kèm thứ tự nhãn. Với nhóm con nhỏ, in số mẫu và điểm theo nhóm. Hai nhóm có thể chồng nhau. Ví dụ “chưa tốt” có cả dấu lẫn phủ định. Bảng bên dưới dùng quy tắc dễ hiểu để sàng lọc. Một câu không dấu có thể là tiếng Anh hoặc số, vì vậy tên nhóm trong thực nghiệm là “không phát hiện dấu” và phải đọc ví dụ để diễn giải.

### Chọn ngưỡng khi có bước đọc lại

**Abstention (từ chối quyết định tự động)** chuyển câu điểm thấp sang người đọc. Xác suất lớn nhất do mô hình ước lượng có thể cao ngay cả khi đoán sai. Dùng validation để chọn ngưỡng theo chi phí đã định. Ví dụ yêu cầu coverage ít nhất $4/6$ và chọn accuracy cao nhất trong số được nhận. Nếu hai ngưỡng ngang nhau, ưu tiên coverage lớn, sau đó ngưỡng thấp. Báo cáo cùng lúc accuracy trên câu được nhận và coverage. Nếu tác vụ cần đặc biệt ưu tiên lớp tiêu cực, có thể chọn ngưỡng cho điểm riêng của lớp đó theo recall và chi phí báo nhầm. [Tài liệu điều chỉnh ngưỡng của scikit-learn](https://scikit-learn.org/stable/modules/classification_threshold.html)

## 💻 Thực hành trên Colab

### Ô 1 – Ma trận và lát cắt

Đầu vào gồm sáu câu tự tạo và nhãn, dự đoán minh họa. Chạy trước.

```python
import re
import unicodedata as ud

from sklearn.metrics import confusion_matrix, f1_score

texts = ["chưa tốt", "cham", "lớp ba", "lop bon", "rất hay", "tot"]
truth = ["neg", "neg", "neu", "neu", "pos", "pos"]
pred = ["neg", "neu", "neu", "neg", "pos", "pos"]
labels = ["neg", "neu", "pos"]

def has_vietnamese_marks(text):
    normalized = ud.normalize("NFD", text.lower())
    return "đ" in normalized or any(ud.combining(c) for c in normalized)

def has_negation(text):
    # Giữ một tập nhỏ từ khóa, kể cả vài cách gõ không dấu.
    pattern = r"\b(không|khong|chưa|chua|chẳng|chang|ko)\b"
    return bool(re.search(pattern, ud.normalize("NFC", text.lower())))

print(confusion_matrix(truth, pred, labels=labels))
print(f"Macro-F1: {f1_score(truth, pred, average='macro'):.3f}")
for name, includes in [
    ("có dấu", has_vietnamese_marks),
    ("không phát hiện dấu", lambda text: not has_vietnamese_marks(text)),
    ("có phủ định", has_negation),
]:
    ids = [i for i, text in enumerate(texts) if includes(text)]
    correct = sum(truth[i] == pred[i] for i in ids)
    print(name, f"{correct}/{len(ids)}")
```

```text
[[1 1 0]
 [1 1 0]
 [0 0 2]]
Macro-F1: 0.667
có dấu 3/3
không phát hiện dấu 1/3
có phủ định 1/1
```

### Ô 2 – Tìm ngưỡng trên validation minh họa

Chạy sau Ô 1. Điểm dưới là giá trị tự tạo đóng vai trò xác suất lớn nhất. Chỉ xét ngưỡng có đủ bốn câu được nhận.

```python
confidence = [0.85, 0.55, 0.72, 0.62, 0.91, 0.70]

choices = []
for threshold in (0.50, 0.60, 0.70, 0.80):
    accepted = [i for i, prob in enumerate(confidence) if prob >= threshold]
    correct = sum(truth[i] == pred[i] for i in accepted)
    print(threshold, len(accepted), correct)
    if len(accepted) >= 4:
        choices.append((correct / len(accepted), len(accepted), -threshold))

accuracy, accepted_count, negative_threshold = max(choices)
print("Ngưỡng đã chọn:", -negative_threshold)
```

```text
0.5 6 4
0.6 5 4
0.7 4 4
0.8 2 2
Ngưỡng đã chọn: 0.7
```

## ⚠️ Lỗi thường gặp

- **Đọc ngược hàng và cột.** Kết luận bỏ sót thành báo nhầm. In thứ tự nhãn và kiểm tra một ô sai bằng mã mẫu.
- **Coi một mẫu đúng là đủ.** Nhóm phủ định có `1/1`. Báo support và thu thêm câu trước khi kết luận.
- **Chọn ngưỡng trên test.** Điểm chấm đã được dùng để điều chỉnh. Chọn trên validation rồi khóa.
- **Báo accuracy sau từ chối mà bỏ coverage.** Một ngưỡng nhận rất ít câu có thể cho điểm cao. In cả hai số.

## 🌍 Ứng dụng

- Tổng đài chuyển phiếu khó cho người trực.
- Giáo dục kiểm tra riêng phản hồi viết không dấu.
- Bán lẻ ưu tiên recall cho nhóm sự cố cần xử lý sớm.

## 📝 Tóm tắt

Ma trận cho biết lớp nào bị lẫn. Lát cắt cho biết loại văn bản nào dễ gặp lỗi. Ngưỡng cần đi cùng mục tiêu, coverage và tập validation.

```text
Nhãn thật + dự đoán → ma trận → F1 và support
Văn bản + dự đoán   → lát cắt → tìm lỗi
Điểm validation   → ngưỡng  → khóa trước test
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Hàng trong ma trận là gì? A. Nhãn thật · B. Nhãn dự đoán · C. Ngưỡng · D. Phiên bản
2. Support là gì? A. Số cột · B. Số mẫu thật · C. Số lỗi · D. Số lần fit
3. Coverage đo gì? A. Tỉ lệ lỗi · B. F1 · C. Tỉ lệ mẫu nhận nhãn tự động · D. Thời gian
4. Chọn ngưỡng từ đâu? A. Từng câu test · B. Bản báo cáo test · C. Tập trộn · D. Validation

**Vận dụng**

5. Lớp có $TP=1$, $FP=1$, $FN=1$. F1? A. 0,5 · B. 1 · C. 0 · D. 0,75
6. Nhận 4 trên 6, đúng cả 4. Coverage? A. 100% · B. Khoảng 66,7% · C. 4% · D. Khoảng 33,3%
7. “chưa ổn” nằm ở nhóm nào trong Ô 1? A. Chỉ phủ định · B. Chỉ có dấu · C. Cả hai · D. Cả ba
8. Với ràng buộc của Ô 2, ngưỡng nào thắng? A. 0,5 · B. 0,6 · C. 0,8 · D. 0,7

**Phân tích**

9. Nhóm chỉ có `1/1` đúng. Báo thế nào? A. Báo cả số mẫu và hạn chế · B. Khẳng định tổng quát · C. Bỏ số mẫu · D. Gộp vào train ngay
10. Ngưỡng có accuracy cao hơn nhưng chỉ nhận 2 câu. Chọn được không theo Ô 2? A. Có vì điểm cao · B. Không, vi phạm coverage tối thiểu · C. Có nếu cùng GPU · D. Có nếu sửa test

## 🛠️ Thực hành

1. **Cơ bản.** Đổi dự đoán thứ hai thành `neg`, chạy lại Ô 1. Đọc ô thay đổi.
2. **Trung bình.** Nạp [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) và chạy Ô 1–3 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). Đo support và accuracy theo phủ định trên validation. Gợi ý dùng mô hình `models["logistic"]` đã fit.
3. **Thử thách.** Đặt mục tiêu coverage mới và viết chính sách cho lớp tiêu cực. Đạt khi nêu chi phí, mô tả phép chấm và khóa ngưỡng trước test.

```python
# TODO 1: Đổi pred[1] và chạy lại phép chấm.
# TODO 2: Dự đoán validation, lọc mã bằng has_negation.
# TODO 3: Viết điều kiện nhận nhãn và thước đo.
min_coverage = None
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Ma trận nhìn theo hướng nào? | Hàng thật, cột đoán. |
| Macro-F1 gộp gì? | F1 từng lớp với trọng số đều. |
| Nhóm phủ định và có dấu có giao không? | Có. |
| Ngưỡng chọn ở đâu? | Validation. |
| Điểm tự động phải đi kèm gì? | Coverage và số mẫu. |

## 🚀 Sang bài sau

Trong đồ án, bạn sẽ giữ cùng split, so ba mô hình và chấm phương án đã chốt. Hãy quyết định trước liệu hệ thống cần bước đọc lại hay chỉ xuất ba nhãn. [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Hàng là thật. B là cột; C và D là thông tin quy trình.
2. **B.** Đếm mẫu thật. A là kích thước ma trận, C chỉ đếm sai, D đo số lượt chạy.
3. **C.** Coverage tính số mẫu nhận tự động trên tổng. A, B là chất lượng, D là tốc độ.
4. **D.** Validation dành cho chọn. A và B dùng thông tin test, C phá vai trò split.
5. **A.** $2/(2+1+1)=0{,}5$. B cần không có lỗi, C cần không có TP, D sai phép chia.
6. **B.** $4/6\approx66{,}7\%$. A là accuracy phần nhận, C sai đơn vị, D là phần từ chối.
7. **C.** Có dấu và có từ “chưa”. A và B thiếu một điều kiện, D thêm nhóm đối lập có dấu.
8. **D.** Ngưỡng nhận 4 câu và đúng cả 4. A và B giữ thêm lỗi, C chỉ nhận 2.
9. **A.** Cần số mẫu khi diễn giải. B và C che độ bất định, D làm đổi thiết kế chấm.
10. **B.** Chính sách yêu cầu ít nhất 4. A bỏ ràng buộc, C không liên quan, D dùng sai tập.

### Lời giải thực hành

1. Ô `neg → neu` giảm từ 1 xuống 0 và ô `neg → neg` tăng từ 1 lên 2.
2. Chạy dưới đây khi đã có `parts`, `models` và hàm của Ô 1. Nếu nhóm rỗng, báo support bằng 0 và điểm là không áp dụng.
3. Ví dụ đặt coverage tối thiểu 80%, dùng recall lớp tiêu cực trong số đoán tự động làm mục tiêu trên validation. Báo cả số tiêu cực được chuyển sang người đọc để người xem phân biệt bỏ sót và chuyển xử lý.

```python
validation = parts["validation"]
text_val = list(validation["sentence"])
y_val = list(validation["sentiment"])
p_val = models["logistic"].predict(text_val)
indices = [i for i, x in enumerate(text_val) if has_negation(x)]
hits = sum(y_val[i] == p_val[i] for i in indices)
print("support:", len(indices), "accuracy:", hits / len(indices) if indices
      else "không áp dụng")
```
