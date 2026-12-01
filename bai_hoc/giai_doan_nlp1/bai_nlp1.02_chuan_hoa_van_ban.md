# Bài NLP1.2 – Chuẩn hóa văn bản tiếng Việt

> **NLP1 · 2 buổi.** Buổi 1 kiểm tra Unicode và dấu tiếng Việt. Buổi 2 viết quy tắc bảo toàn tín hiệu cảm xúc.

## 🎯 Sau bài này bạn có thể

- Kiểm tra hai kiểu mã hóa Unicode của cùng chữ.
- Viết hàm chuẩn hóa khoảng trắng, chữ hoa và vài cách viết tắt.
- So sánh trước và sau xử lý ở câu có emoji hoặc phủ định.
- Ghi lý do và kiểm tra hồi quy cho từng quy tắc.

## 🔗 Ôn nhanh

NLP1.1 xác định đầu vào là câu phản hồi và nhãn là cảm xúc. Bài 1.4 giúp đọc, lọc và đếm chuỗi trong bảng.

## 🧩 Đố trước khi chạy

Hai câu cùng hiện “ổn” trên màn hình. Một câu được dán từ ứng dụng khác; câu kia gõ trực tiếp. Python sẽ trả gì khi so sánh? Với câu “ko ổn 😡”, mô hình còn thấy tín hiệu nào nếu ta xóa `ko` và emoji?

## 💡 Trực giác

Giống việc thống nhất cách viết trong một cuốn từ điển. Bạn có thể gộp hai cách ghi cùng chữ. Trước khi gộp hai câu, hãy kiểm tra người đọc có còn hiểu như cũ.

## 📖 Từ mã ký tự đến quy tắc theo tác vụ

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Code point | Điểm mã | Số Unicode gán cho một đơn vị mã hóa. | `ord("a")` bằng 97. |
| Unicode normalization | Chuẩn hóa Unicode | Đưa các cách mã hóa tương đương về cùng dạng. | NFC cho `a` cộng dấu sắc thành `á`. |
| Negation | Phủ định | Từ hoặc cụm làm đổi ý của phần liên quan. | “chưa tốt” và “tốt”. |
| Text normalization | Chuẩn hóa văn bản | Áp dụng quy tắc nhất quán cho chuỗi. | Gộp khoảng trắng thừa. |
| Teencode | Cách viết biến thể trên mạng | Dùng dạng viết quen trong một cộng đồng. | “ko” có thể mang nghĩa “không”. |

**NFC (dạng chuẩn hóa Unicode tổ hợp)** có thể gộp điểm mã chữ và dấu thành chữ dựng sẵn nếu Unicode quy định chúng tương đương. Gộp `a` và dấu sắc tạo `á`, từ hai điểm mã còn một. NFC giữ dấu. Quy tắc bỏ dấu có thể làm “má” và “mà” cùng thành “ma”. Các cách đặt dấu khác vị trí như “hoà” và “hòa” cần quy ước chính tả riêng. [Unicode UAX #15](https://www.unicode.org/reports/tr15/)

| Chuỗi đầu vào | Chuỗi chuẩn hóa trong bài | Quyết định |
|---|---|---|
| `"  RẤT   ổn "` | `"rất ổn"` | Bỏ chênh lệch hoa thường và khoảng trắng. |
| `"ko ổn 😡"` | `"không ổn 😡"` | Giữ phủ định và emoji. |
| `"k ổn"` | `"k ổn"` | Chờ đủ ngữ cảnh để giải nghĩa `k`. |
| `"chưa ổn"` | `"chưa ổn"` | Giữ từ chỉ trạng thái. |
| `"tot"` | `"tot"` | Ghi nhận câu không dấu để đo riêng. |

Chữ hoa có thể mang sắc thái trong “TỆ QUÁ”. Nếu mục tiêu là đo cường độ, lưu đặc trưng đó trước khi hạ chữ. Emoji là ký hiệu trực quan, ví dụ 😡 gợi tức giận trong câu phàn nàn. Nghĩa vẫn phụ thuộc câu. Luôn giữ bản gốc theo quyền truy cập và tạo cột xử lý riêng.

## 💻 Thực hành trên Colab

### Ô 1 – Nhìn vào điểm mã

Chạy trên hai chuỗi tự tạo.

```python
import unicodedata as ud

composed = "á"
decomposed = "a\u0301"

# Xem chuỗi trước và sau khi đưa về NFC.
print(len(composed), len(decomposed), composed == decomposed)
print(composed == ud.normalize("NFC", decomposed))
```

```text
1 2 False
True
```

### Ô 2 – Viết hàm và kiểm tra

Chạy sau Ô 1. Từ điển thử nghiệm chỉ có `ko`. Regex dùng biên từ để giữ “kok”. Dấu câu đứng sát dạng viết tắt vẫn được giữ.

```python
import re

def normalize_feedback(text):
    canonical = ud.normalize("NFC", text)
    compact = " ".join(canonical.lower().split())
    # Thay cách viết tắt khi đứng thành một đơn vị riêng.
    return re.sub(r"\bko\b", "không", compact)

examples = ["  RẤT   ổn ", "ko ổn 😡", "KO!", "kok", "chưa ổn"]
for raw in examples:
    cleaned = normalize_feedback(raw)
    assert normalize_feedback(cleaned) == cleaned
    print(cleaned)
```

```text
rất ổn
không ổn 😡
không!
kok
chưa ổn
```

## ⚠️ Lỗi thường gặp

- **Đồng nhất NFC với bỏ dấu.** Chữ “tệ” mất dấu sau xử lý. Kiểm tra từng bước và giữ NFC cho baseline.
- **Thay chuỗi con.** `replace("ko", "không")` sửa cả “kok”. Dùng biên từ và ca kiểm thử sát dấu câu.
- **Xóa từ phủ định hoặc emoji.** Hai câu đối lập thành cùng dữ liệu. So bảng trước và sau.
- **Học quy tắc từ tập test.** Từ điển chứa cách viết chỉ thấy sau khi chấm. Rút quy tắc từ train, chọn bằng validation.

## 🌍 Ứng dụng

- Tổng đài chuẩn hóa tin nhắn để giảm biến thể của từ viết tắt.
- Thư viện số đồng nhất mã Unicode trong tiêu đề khi tìm kiếm.
- Thương mại điện tử kiểm tra ảnh hưởng của emoji khi phân loại đánh giá.

## 📝 Tóm tắt

- Chuẩn hóa Unicode giúp so sánh các chuỗi tương đương.
- Giữ các dấu hiệu có thể đổi nghĩa, rồi đo ảnh hưởng từng phép biến đổi.
- Lưu cấu hình và câu kiểm thử trước khi áp dụng hàng loạt.

```text
Câu gốc → NFC → khoảng trắng, kiểu chữ → quy tắc theo tác vụ
     └───────────────────────────────→ đối chiếu trước và sau
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. NFC tác động trực tiếp lên gì? A. Nhãn · B. Biểu diễn Unicode · C. Split · D. Điểm F1
2. “Chưa” trong “chưa ổn” biểu thị gì? A. Tên riêng · B. Emoji · C. Phủ định · D. Định danh
3. Cần lưu gì để đối chiếu chuẩn hóa? A. Chuỗi gốc và chuỗi xử lý · B. GPU · C. Chỉ nhãn · D. Chỉ seed
4. `len("a\u0301")` bằng bao nhiêu? A. 0 · B. 1 · C. 3 · D. 2

**Vận dụng**

5. Ô 2 trả gì cho `"KO!"`? A. `"ko"` · B. `"không!"` · C. `"không"` · D. `"KO!"`
6. Muốn tránh đổi “kok” thì chọn gì? A. Thay mọi chuỗi con · B. Xóa từ · C. Mẫu có biên từ · D. Hạ seed
7. Khi gặp “bài tốt 😡”, nên thử gì trước? A. Giữ emoji và kiểm tra ngữ cảnh · B. Xóa cả câu · C. Sửa nhãn test · D. Chỉ giữ emoji
8. `" ".join("rất\t tốt".split())` trả gì? A. `"rấttốt"` · B. `"rất  tốt"` · C. `"rất"` · D. `"rất tốt"`

**Phân tích**

9. Sau khi bỏ dấu, “má” và “mà” cùng thành “ma”. Ý nghĩa là gì? A. Tăng số từ · B. Mất một phân biệt có thể hữu ích · C. Nhãn tự đổi · D. NFC lỗi
10. Có hai phương án emoji. Dùng dữ liệu nào để chọn? A. Test nhiều lần · B. Bỏ chấm · C. Validation giữ riêng · D. Mẫu đã fit để báo tổng quát

## 🛠️ Thực hành

1. **Cơ bản.** Thêm “ko, chưa ổn” vào ca kiểm tra. Dự đoán rồi so chuỗi thật.
2. **Trung bình.** Nạp [UIT-VSFC train](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). Đếm câu đổi qua hàm. Gợi ý tách riêng số câu đổi sau NFC.
3. **Thử thách.** Đề xuất thêm một quy tắc teencode. Đạt khi có ví dụ đúng, phản ví dụ, bộ kiểm thử và giải thích ảnh hưởng có thể có đến nhãn.

```python
# TODO 1: Kiểm thử chuỗi có dấu câu sát từ viết tắt.
# TODO 2: Đếm câu đổi trong source["train"]["sentence"].
# TODO 3: Thêm quy tắc và ca bảo toàn ý của câu.
cases = {"ko, chưa ổn": None}
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| NFC làm gì? | Đưa biểu diễn tương đương về cùng dạng. |
| Vì sao lưu bản gốc? | So tác động của biến đổi. |
| “ko” cần đổi thành gì trong bài? | “không” khi đứng riêng. |
| Từ phủ định cần giữ? | Ví dụ “không”, “chưa”, “chẳng”. |
| Hàm ổn định khi chạy lại nghĩa là gì? | Áp dụng lần hai cho cùng kết quả. |

## 🚀 Sang bài sau

Khoảng trắng giúp tách “học sinh” thành hai mảnh. Vậy mô hình nên dùng hai mảnh đó hay một từ? [NLP1.3](bai_nlp1.03_tach_cau_tach_tu.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** NFC thay cách biểu diễn. A là đích, C là phân tập, D là thước đo.
2. **C.** “Chưa” phủ định trạng thái đã ổn. A là danh xưng, B là ký hiệu, D nhận diện người.
3. **A.** Hai cột cho thấy tác động. B là phần cứng, C và D thiếu chuỗi.
4. **D.** Một điểm mã chữ và một điểm mã dấu. B ứng với `á` dựng sẵn, A và C sai số.
5. **B.** Hàm hạ chữ và thay `ko`, giữ `!`. A thiếu bước thay, C mất dấu câu, D giữ nguyên đầu vào.
6. **C.** Biên từ chặn khớp bên trong “kok”. A gây lỗi, B mất tín hiệu, D thuộc ngẫu nhiên.
7. **A.** Cần nhìn cả câu. B mất mẫu, C tác động tập chấm, D bỏ ngữ cảnh chữ.
8. **D.** `split()` lấy hai mảnh, `join()` chèn một dấu cách. A thiếu cách, B giữ hai cách, C làm mất “tốt”.
9. **B.** Dấu phân biệt hai từ. A ngược tác động, C không nằm trong phép đổi chuỗi, D nhầm phép bỏ dấu với NFC.
10. **C.** Validation dùng chọn phương án. A làm rò rỉ, B thiếu đối chứng, D chỉ đo lại tài liệu đã học.

### Lời giải thực hành

1. `normalize_feedback("ko, chưa ổn")` cho `"không, chưa ổn"`.
2. Chạy đoạn dưới khi đã có `source` và hàm ở Ô 2. Hai số đếm có thể chồng lấn.
3. Ví dụ thử `"hok" → "không"` khi đứng riêng. Kiểm thử “hok ổn”, “hok!” và giữ nguyên “chok”, rồi đọc thủ công vài câu chứa “hok” trong train trước khi thêm.

```python
sentences = source["train"]["sentence"]
print("Đổi vì NFC:", sum(ud.normalize("NFC", x) != x for x in sentences))
print("Đổi qua cả hàm:", sum(normalize_feedback(x) != x for x in sentences))
```
