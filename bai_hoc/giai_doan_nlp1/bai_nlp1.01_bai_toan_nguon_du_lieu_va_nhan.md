# Bài NLP1.1 – Bài toán NLP, nguồn dữ liệu và nhãn

> **NLP1 · 2 buổi.** Buổi 1 đặc tả tác vụ và gán nhãn thử. Buổi 2 kiểm tra nguồn và xử lý bất đồng.

## 🎯 Sau bài này bạn có thể

- Viết đặc tả gồm đơn vị đầu vào, đầu ra và tiêu chí chấm.
- Phân biệt nhãn cảm xúc và chủ đề trên cùng câu.
- Xây quy tắc cho câu khó và ghi lại bất đồng.
- Lập phiếu nguồn dữ liệu và kiểm tra thông tin định danh.

## 🔗 Ôn nhanh

Bài 1.11 chia dữ liệu theo vai trò. Bài 2.4–2.5 giúp đọc lỗi phân loại. Bài 2.17 đưa các bước xử lý vào cùng quy trình.

## 🧩 Một phản hồi, hai câu hỏi

Phòng đào tạo nhận câu “Phòng máy sạch nhưng mạng hay rớt”. Đội kỹ thuật cần biết câu nói về cơ sở vật chất. Nhân viên ưu tiên đọc phàn nàn cần biết câu nêu vấn đề gì. Hãy thử ghi hai nhãn cho câu trước khi đọc tiếp.

## 💡 Trực giác

Gán nhãn giống phân thư. Một lá thư có thể mang nhãn “phòng máy” ở quầy phân công và “cần xem sớm” ở quầy xử lý. Quy định mỗi quầy quyết định cách đọc cùng một lá thư.

## 📖 Đặc tả và hướng dẫn gán nhãn

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Natural Language Processing (NLP) | Xử lý ngôn ngữ tự nhiên | Dùng máy tính để xử lý dữ liệu ngôn ngữ. | Phân loại phản hồi khảo sát. |
| Corpus | Tập văn bản | Các văn bản được gom cho một mục đích. | Các câu khảo sát cuối kỳ. |
| Annotation | Gán nhãn | Người đọc áp dụng hướng dẫn để tạo nhãn chuẩn. | Gán “mạng hay rớt” là tiêu cực. |
| Personally identifiable information (PII) | Thông tin có thể định danh | Dữ kiện có thể nhận diện người trực tiếp hoặc khi kết hợp. | Email, mã sinh viên, lớp nhỏ kèm tên. |

### Đặc tả cho phòng đào tạo

- **Người dùng và quyết định.** Nhân viên ưu tiên xem phản hồi cần cải thiện.
- **Đầu vào.** Một câu phản hồi, kèm mã mẫu riêng. Chấp nhận lỗi gõ và tiếng Anh xen kẽ.
- **Đầu ra.** Một trong ba nhãn cảm xúc. Câu thiếu ngữ cảnh được gắn cờ để phân xử trước khi chốt nhãn.
- **Chấm.** Dùng **Macro-F1 (F1 trung bình theo lớp)** trên dữ liệu giữ riêng. Nó cho lớp trung tính cùng trọng số với lớp tích cực và tiêu cực. NLP1.7 hướng dẫn cách tính.
- **Phạm vi.** Nhãn mô tả câu phản hồi. Đánh giá chất lượng giảng viên cần thêm ngữ cảnh và dữ liệu.

| Câu tự tạo | Nhãn theo quy ước lớp học | Lý do |
|---|---|---|
| Bài giảng dễ hiểu. | Tích cực | Có lời khen. |
| Phòng máy hay mất mạng. | Tiêu cực | Có vấn đề cụ thể. |
| Lớp có 30 sinh viên. | Trung tính | Nêu sự kiện. |
| Phòng máy sạch nhưng mạng hay rớt. | Tiêu cực | Quy ước ưu tiên vấn đề cần xử lý. |
| Hay quá, lại mất mạng! | Tiêu cực | Ngữ cảnh sự cố gợi ý mỉa mai. |
| Như lần trước. | Cần xem lại | Cần thêm ngữ cảnh. |

Quy ước này dùng cho dữ liệu tự tạo. Với corpus có sẵn, giữ nhãn gốc khi làm bài đối chứng và ghi riêng những ca khác quy ước.

### Nguồn và mức đồng thuận

Lập phiếu gồm đơn vị công bố, cách lấy mẫu, phiên bản, điều kiện sử dụng, trường dữ liệu và cách xử lý định danh. Bộ UIT-VSFC có nhãn cảm xúc và chủ đề. Thẻ ghi giấy phép `unknown`. Ghi trạng thái đó và xác nhận điều kiện với bên cung cấp trước khi phân phối lại hay dùng ngoài phạm vi đã được phép. [Thẻ dữ liệu UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

**Raw agreement (tỉ lệ đồng thuận thô)** là $m/n$. Hai người đồng thuận ở $m=4$ trong $n=5$ câu có hai lượt gán, được $4/5=80\%$. Đọc cả cặp nhãn bất đồng để phát hiện quy tắc thiếu. Nếu cả hai hay chọn lớp đa số, tỉ lệ chung có thể che bất đồng ở lớp hiếm.

## 💻 Thực hành trên Colab

### Ô 1 – Đo đồng thuận

Hai lượt gán dưới đây dùng cho năm câu tự tạo đầu bảng. Chạy ô này trước.

```python
reader_a = ["pos", "neg", "neu", "neg", "neg"]
reader_b = ["pos", "neg", "neu", "pos", "neg"]
assert len(reader_a) == len(reader_b)

# Giữ mã mẫu để mở lại đúng câu có bất đồng.
disagreements = [
    i for i, (a, b) in enumerate(zip(reader_a, reader_b), start=1)
    if a != b
]
print(f"Đồng thuận: {1 - len(disagreements) / len(reader_a):.0%}")
print("Câu cần xem lại:", disagreements)
```

```text
Đồng thuận: 80%
Câu cần xem lại: [4]
```

### Ô 2 – Che một email

Chạy độc lập trên câu tự tạo.

```python
import re

text = "Gửi góp ý về lịch học tới demo@example.com."
pattern = r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
# Giữ phần câu cần đọc để phân loại.
print(re.sub(pattern, "[EMAIL]", text))
```

```text
Gửi góp ý về lịch học tới [EMAIL].
```

## ⚠️ Lỗi thường gặp

- **Trộn chủ đề và cảm xúc.** Cùng cột có “lịch học” và “tiêu cực”. Tách hai trường, ghi cách mã hóa.
- **Ép câu mơ hồ thành trung tính.** Nhiều câu thiếu ngữ cảnh dồn về một lớp. Thêm cờ và quy trình phân xử.
- **Chỉ che email.** Báo cáo vẫn có tên kèm mã lớp. Kiểm tra các dấu hiệu có thể nhận diện khi kết hợp.

## 🌍 Ứng dụng

- Giáo dục dùng chủ đề để phân công, cảm xúc để ưu tiên đọc.
- Bán lẻ định tuyến phiếu yêu cầu trả hàng.
- Vận tải tổng hợp vấn đề trong phản hồi theo tuyến.

## 📝 Tóm tắt

Chốt người dùng, đơn vị, nhãn, quy tắc cho câu khó và tiêu chí chấm. Ghi nguồn trước khi chia tập.

```text
Phản hồi
  ├─ Đặc tả → đơn vị, nhãn, thước đo
  ├─ Gán nhãn → ví dụ khó, đọc đôi, phân xử
  └─ Nguồn → phiên bản, quyền sử dụng, che định danh
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Đơn vị đầu vào? A. Giảng viên · B. Một câu · C. Một kỳ · D. Một nhãn
2. “Cơ sở vật chất” là loại nhãn nào? A. Cảm xúc · B. Định danh · C. Chủ đề · D. Xác suất
3. PII là gì? A. Dữ kiện có thể định danh · B. Số tầng · C. Lớp đa số · D. Tập test
4. Macro-F1 cho các lớp trọng số thế nào? A. Theo số câu · B. Theo số email · C. Theo độ dài · D. Bằng nhau

**Vận dụng**

5. Hai người đồng ý 6 trên 8 câu. Tỉ lệ? A. 25% · B. 75% · C. 60% · D. 80%
6. Theo quy ước bài, “bài hay nhưng không nghe rõ” có nhãn gì? A. Tích cực · B. Trung tính · C. Tiêu cực · D. Chủ đề
7. Thay email bằng gì để giữ phần còn lại? A. `[EMAIL]` · B. Email gốc · C. Nhãn · D. Mã mẫu
8. “Như hôm qua” thiếu ngữ cảnh. Làm gì trước? A. Xóa test · B. Gán tích cực · C. Gán chủ đề · D. Gắn cờ xem lại

**Phân tích**

9. Hai người chủ yếu chọn cùng một lớp và đồng thuận cao. Cần kiểm tra gì? A. Font · B. Bảng cặp nhãn và câu bất đồng · C. GPU · D. Dung lượng
10. Muốn chấm dự đoán cảm xúc, lấy trường nào làm đích? A. Mã mẫu · B. Chủ đề · C. Cảm xúc · D. Email

## 🛠️ Thực hành

1. **Cơ bản.** Thêm một câu cùng nhãn `neu` vào hai danh sách. Chạy lại Ô 1 và tính tay.
2. **Trung bình.** Nạp train của [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). Đếm từng nhãn trong `sentiment` và `topic` bằng `Counter`.
3. **Thử thách.** Viết đặc tả phản hồi ở miền khác và cho hai người gán độc lập. Đạt khi có quy tắc cho câu khen lẫn chê, bảng bất đồng và bản hướng dẫn đã sửa.

```python
from collections import Counter

# TODO 1: Thêm nhãn vào hai lượt đọc rồi tính lại.
# TODO 2: Đếm hai cột trong source["train"].
# TODO 3: Điền đặc tả và lưu ca bất đồng theo mã mẫu.
spec = {"input": None, "labels": [], "ambiguous_rule": None}
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Corpus là gì? | Tập văn bản phục vụ một mục tiêu. |
| Đơn vị của bài? | Một câu phản hồi. |
| Chủ đề và cảm xúc hỏi gì? | Nói về gì, đánh giá ra sao. |
| Đồng thuận thô? | Số đồng thuận chia số câu được đánh giá đôi. |
| Câu mơ hồ xử lý ra sao? | Gắn cờ, bổ sung ngữ cảnh và phân xử. |

## 🚀 Sang bài sau

Hai dòng trông giống nhau có thể dùng hai chuỗi Unicode khác nhau. Hãy thử phép so sánh bằng ở [NLP1.2](bai_nlp1.02_chuan_hoa_van_ban.md).

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Một câu là một mẫu. A là người, C là phạm vi thu thập, D là đầu ra.
2. **C.** Cụm này chỉ đối tượng. A chỉ thái độ, B chỉ người, D là số.
3. **A.** PII có thể nhận diện người. B là kiến trúc, C là phân bố, D là vai trò dữ liệu.
4. **D.** Trung bình đều theo lớp. A là cách tính có trọng số theo số mẫu, B và C thuộc đặc điểm văn bản.
5. **B.** $6/8=75\%$. A là phần bất đồng, C và D sai phép chia.
6. **C.** “Không nghe rõ” là vấn đề cần xử lý. A bỏ qua vế sau, B bỏ qua đánh giá, D đổi tác vụ.
7. **A.** Dấu thay thế giữ ngữ cảnh. B để lộ email, C và D thuộc trường khác.
8. **D.** Cần ngữ cảnh trước. A động vào tập chấm, B đoán thái độ, C đổi mục tiêu.
9. **B.** Bảng cặp cho thấy lớp nào có bất đồng. A, C và D không cho biết cách hai người gán.
10. **C.** Cảm xúc là đích tác vụ. A dùng truy vết, B dùng cho tác vụ khác, D là thông tin định danh.

### Lời giải thực hành

1. Đồng thuận mới là $5/6$, khoảng 83,3%. Câu 4 vẫn cần phân xử.
2. Chạy đoạn dưới sau khi nạp `source`. So tên lớp trong thẻ dữ liệu với mã in ra.
3. Với giao hàng, dùng một câu làm đầu vào. Gán tiêu cực cho “giao nhanh nhưng móp hộp” nếu mục tiêu ưu tiên sự cố. Ghi mã mẫu, hai nhãn và nhãn sau phân xử. Bổ sung câu này vào hướng dẫn.

```python
from collections import Counter

for column in ("sentiment", "topic"):
    print(column, sorted(Counter(source["train"][column]).items()))
```
