# Bài NLP1.4 – Kiểm tra nhãn, khử trùng và chia tập

> **NLP1 · 2 buổi.** Buổi 1 kiểm tra nhãn và mẫu trùng. Buổi 2 chọn cách chia theo tình huống sử dụng.

## 🎯 Sau bài này bạn có thể

- Tách mẫu trùng nguyên văn, gần trùng và trùng nhưng khác nhãn.
- Tính độ giống Jaccard và kiểm tra ca phủ định trước khi gộp.
- Chia tập theo nhóm hoặc thời gian và kiểm tra phần giao.
- Lưu mã mẫu, tập và lý do loại để tái lập kết quả.

## 🔗 Ôn nhanh

Bài 1.11 phân vai train, validation và test. NLP1.1–NLP1.3 giúp kiểm tra nhãn và khóa văn bản.

## 🧩 Tìm nguyên nhân điểm cao

Một biểu mẫu cho phép gửi lại. Câu “bài giảng dễ hiểu” ở train và “Bài giảng dễ hiểu ” ở test. Sau khi thu dữ liệu từ một học kỳ khác, điểm giảm. Hãy chỉ ra thông tin nào mô hình có thể đã thấy trước khi chấm.

## 💡 Trực giác

Nếu đề thi chứa phần lớn câu đã xuất hiện trong đề ôn, điểm phản ánh một phần trí nhớ. Đề phù hợp cần thay đổi đúng thứ sẽ thay đổi khi dùng thật, chẳng hạn người viết hoặc học kỳ.

## 📖 Chọn đơn vị giữ riêng

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Data leakage | Rò rỉ dữ liệu | Mô hình hoặc cách chọn mô hình nhận thông tin ngoài phạm vi huấn luyện. | Bản sao câu test nằm ở train. |
| Exact duplicate | Mẫu trùng chính xác | Hai hàng có nội dung giống theo khóa đã định. | Khác chữ hoa nhưng cùng khóa sau NFC và hạ chữ. |
| Near duplicate | Mẫu gần trùng | Hai hàng giống đáng kể nhưng khác vài chi tiết. | “slide rất rõ” và “slide rõ”. |
| Group split | Chia theo nhóm | Mỗi nhóm thuộc đúng một tập. | Mọi câu cùng mã tài liệu nằm chung tập. |
| Temporal split | Chia theo thời gian | Tập đánh giá đến sau dữ liệu dùng để huấn luyện và chọn mô hình. | Học kỳ mới nhất dùng chấm cuối. |

Khóa trùng nên dùng NFC, hạ chữ và gộp khoảng trắng. Sau đó kiểm tra các khóa có nhiều nhãn. Đọc lại ngữ cảnh và hướng dẫn trước khi sửa, loại hoặc giữ kèm ghi chú. Câu “Ổn” có thể mang nghĩa khác nhau theo câu hỏi khảo sát. Ghi cả số mẫu ban đầu và số còn lại.

**Jaccard similarity (độ giống Jaccard)** của hai tập token $A$ và $B$ là $J(A,B)=|A\cap B|/|A\cup B|$. Hai vạch đứng đếm số phần tử khác nhau. Kết quả không có đơn vị, từ 0 đến 1 khi hợp khác rỗng. “slide rõ” và “slide rất rõ” có 2 từ chung trên 3 từ khác nhau, được $2/3$. “bài này ổn” và “bài này không ổn” được $3/4$ dù mang nghĩa đối lập. Dùng Jaccard để tạo ứng viên cho người đọc, có thể kiểm tra thêm thứ tự và phủ định. So mọi cặp phù hợp với ví dụ nhỏ. Tập lớn cần giới hạn ứng viên trước khi so.

| Khi cần chấm trên | Cách chia | Kiểm tra |
|---|---|---|
| Câu mới từ tài liệu khác | Theo mã tài liệu | Không giao mã tài liệu. |
| Người viết mới | Theo mã người viết | Không giao mã người. |
| Kênh hoặc đơn vị mới | Giữ riêng nguồn cần kiểm tra | Ghi nguồn và phân bố từng lớp. |
| Đợt triển khai sau | Sắp theo thời gian | Train trước validation, validation trước test. |

Nếu cùng tác giả và gần trùng là hai ràng buộc bắt buộc, gom các mẫu nối với nhau qua một trong hai quan hệ rồi chia theo nhóm đã gom. Cũng cần xem các nhóm có quá lớn và các tập có đủ lớp. Với split công bố sẵn, có thể giữ nguyên để đối chứng hoặc lọc bản trùng theo quy tắc đã định trước và công bố đây là split đã lọc. Báo số loại ở từng tập. [Tài liệu scikit-learn về rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

## 💻 Thực hành trên Colab

### Ô 1 – Liệt kê khóa xung đột

Đầu vào tự tạo gồm mã mẫu, mã người, chuỗi và nhãn. Chạy ô trước.

```python
from collections import defaultdict
from unicodedata import normalize

rows = [
    (1, "a", "Sáng rõ", "pos"),
    (2, "b", " sáng  rõ ", "neu"),
    (3, "a", "slide rõ", "pos"),
    (4, "c", "slide rất rõ", "pos"),
    (5, "d", "khó nghe", "neg"),
    (6, "e", "lớp học tầng ba", "neu"),
]

def key(text):
    return " ".join(normalize("NFC", text).lower().split())

by_key = defaultdict(list)
for sample_id, _, text, label in rows:
    by_key[key(text)].append((sample_id, label))

for text, records in by_key.items():
    if len({label for _, label in records}) > 1:
        print(text, records)
```

```text
sáng rõ [(1, 'pos'), (2, 'neu')]
```

### Ô 2 – Kiểm tra cặp và chia bằng mã người

Chạy sau Ô 1. Trong dữ liệu minh họa, hai hàng xung đột được đưa ra khỏi tập để phân xử. Hai mẫu gần trùng 3 và 4 được giữ cùng tập. Nhóm được gán cố định, không dùng số ngẫu nhiên.

```python
def jaccard(left, right):
    a, b = set(key(left).split()), set(key(right).split())
    # Quy ước trả 0 nếu cả hai tập rỗng.
    return len(a & b) / len(a | b) if a | b else 0.0

print(round(jaccard(rows[2][2], rows[3][2]), 3))

assignment = {"a": "train", "c": "train", "d": "validation", "e": "test"}
split_ids = defaultdict(list)
for sample_id, writer, _, _ in rows:
    if sample_id not in {1, 2}:
        split_ids[assignment[writer]].append(sample_id)
print(dict(split_ids))
```

```text
0.667
{'train': [3, 4], 'validation': [5], 'test': [6]}
```

Đây là ví dụ về ranh giới, với số mẫu quá ít để chấm mô hình. Với dữ liệu đủ lớn, kiểm tra thêm giao khóa, giao nhóm, ca gần trùng và số mẫu mỗi lớp.

## ⚠️ Lỗi thường gặp

- **Chia từng hàng rồi mới phát hiện tác giả trùng.** Kiểm tra giao mã người và chia lại theo nhóm.
- **Gộp máy móc các cặp có điểm giống cao.** Câu phủ định mất nhãn. Đọc lại cặp trước khi gộp.
- **Báo điểm split sau lọc như split gốc.** Mẫu số khác nhưng báo cáo dùng cùng tên. Ghi rõ phiên bản, số mẫu và chính sách.
- **Chia nhóm nhưng thiếu lớp.** Đếm nhãn trước khi khóa split. Khi có đủ nhóm, điều chỉnh cách phân bổ theo quy tắc đã định.

## 🌍 Ứng dụng

- Giáo dục chia phản hồi theo học kỳ để mô phỏng lần khảo sát tới.
- Bảo trì chia theo phiếu để các dòng cùng sự cố nằm chung.
- Bán lẻ giữ riêng kênh mới để đo thay đổi cách viết.

## 📝 Tóm tắt

Kiểm tra nhãn, phát hiện trùng và chốt đơn vị giữ riêng trước khi học. Lưu bảng split cùng mã mẫu.

```text
Mẫu → khóa văn bản → xung đột / trùng / gần trùng
    → nhóm hoặc mốc thời gian → chia → kiểm tra giao và phân bố
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Mẫu trùng giữa train và test có thể gây gì? A. Rò rỉ · B. NFC · C. Đổi GPU · D. Đổi nhãn tự động
2. Jaccard dùng mẫu số nào? A. Giao · B. Hợp · C. Độ dài câu đầu · D. Số lớp
3. Chia theo nhóm giữ gì? A. Mọi nhãn cùng tập · B. Cùng số hàng · C. Cùng nhóm trong một tập · D. Cùng độ dài
4. Test theo thời gian thường ở đâu? A. Trước train · B. Trộn tùy ý · C. Giao train · D. Sau validation

**Vận dụng**

5. Hai tập có 2 phần tử chung và hợp có 4. Jaccard? A. 0,5 · B. 2 · C. 4 · D. 0
6. Hai dòng cùng khóa nhưng khác nhãn. Làm gì trước? A. Chọn dòng đầu · B. Đọc lại ngữ cảnh và nhãn · C. Xóa cả train · D. Đổi seed
7. Cần chấm trên tác giả mới. Giữ riêng gì? A. Những ký tự đầu · B. Mỗi hàng ngẫu nhiên · C. Mã tác giả · D. Mỗi nhãn
8. Một cặp chỉ thêm “không”. Điểm giống cao dẫn đến gì? A. Tự gộp · B. Chuyển cả hai thành tích cực · C. Xóa từ phủ định · D. Đánh dấu để đọc lại

**Phân tích**

9. A gần B, B gần C. Muốn không tách bất kỳ cặp nào trong hai cặp này, chọn gì? A. Gom A, B, C · B. Chỉ gom A, B · C. Chỉ gom B, C · D. Chia cả ba
10. Kết quả sau lọc trùng có thể so trực tiếp như cùng split gốc không? A. Có nếu cùng seed · B. Chỉ khi dùng tập và cách chấm giống nhau · C. Có nếu cùng GPU · D. Có nếu cùng số lớp

## 🛠️ Thực hành

1. **Cơ bản.** Thêm bản đổi chữ hoa của dòng 5 với nhãn khác. Chạy lại Ô 1 và đọc khóa xung đột mới.
2. **Trung bình.** Nạp [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). Đếm giao khóa train và validation. Gợi ý dùng `set`.
3. **Thử thách.** Lập split cho dữ liệu tự tạo có mã tác giả và ngày. Đạt khi nêu tình huống sử dụng, có kiểm tra giao và ghi cách xử lý tác giả xuất hiện ở nhiều mốc.

```python
# TODO 1: Thêm hàng vào rows và chạy lại vòng lặp Ô 1.
# TODO 2: So giao khóa của train và validation.
# TODO 3: Lưu mã mẫu, nhóm, ngày và tập đã chốt.
manifest = []
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Trùng chính xác theo gì? | Theo khóa nội dung đã định. |
| Một khóa có nhiều nhãn cần làm gì? | Đọc lại và phân xử theo quy tắc. |
| Jaccard so gì? | Số phần tử chung trên số phần tử hợp. |
| Khi nào chia theo tác giả? | Khi muốn đo trên người viết chưa gặp. |
| Lưu gì để biết mẫu thuộc tập nào? | Mã mẫu và tập, kèm chính sách. |

## 🚀 Sang bài sau

Sau khi khóa split, ta biến các câu thành ma trận. Cột của ma trận nên được học từ dữ liệu nào? [NLP1.5](bai_nlp1.05_bag_of_words_tfidf_ngram.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Bản trùng đưa câu chấm vào quá trình học. B là chuẩn hóa, C là tài nguyên, D không tự xảy ra.
2. **B.** Hợp là tổng phần tử khác nhau. A là tử số, C và D đo thứ khác.
3. **C.** Nhóm là đơn vị chia. A làm thiếu lớp, B và D chưa được đảm bảo.
4. **D.** Dữ liệu muộn chấm cho tương lai. A, B và C phá thứ tự.
5. **A.** $2/4=0{,}5$. B và C là số đếm, D chỉ đúng khi giao rỗng.
6. **B.** Xung đột cần phân xử. A tùy tiện, C loại quá nhiều, D giữ nguyên xung đột.
7. **C.** Giữ riêng theo mã người. A, B và D vẫn có thể trùng tác giả.
8. **D.** “Không” có thể đảo nghĩa. A và C mất phân biệt, B sửa nhãn vô căn cứ.
9. **A.** B nối A với C. B và C mỗi đáp án bỏ một cặp, D tách cả hai.
10. **B.** Sau lọc là bài chấm khác. A, C và D không đảm bảo cùng mẫu.

### Lời giải thực hành

1. Thêm `(7, "f", "KHÓ NGHE", "neu")`. Khóa “khó nghe” có nhãn `neg` và `neu`.
2. Đo số **khóa** giao nhau. Một khóa có thể đại diện cho nhiều dòng. Chạy đoạn dưới sau Ô 1 và sau khi nạp `source`.
3. Ví dụ chấm trên đợt mới của các tác giả mới. Chọn mốc ngày trước, rồi giữ lại ở tập sau các tác giả chưa có ở tập trước. Công bố số dòng bỏ và kiểm tra cả thời gian lẫn giao mã.

```python
train_keys = {key(text) for text in source["train"]["sentence"]}
val_keys = {key(text) for text in source["validation"]["sentence"]}
print(len(train_keys & val_keys))
```
