# Bài NLP1.3 – Tách câu, tách từ và đơn vị biểu diễn

> **NLP1 · 2 buổi.** Buổi 1 chọn đơn vị. Buổi 2 kiểm tra từ ghép, tên và văn bản lẫn tiếng Anh.

## 🎯 Sau bài này bạn có thể

- Tách câu bằng quy tắc đơn giản và chỉ ra ca hỏng.
- So khớp cụm bằng âm tiết, từ và ký tự trên cùng văn bản.
- Viết bộ ghép cụm nhỏ và kiểm tra bằng ví dụ khó.
- Giải thích vì sao cần lưu phiên bản của bộ tách từ.

## 🔗 Ôn nhanh

NLP1.2 chuẩn hóa NFC và khoảng trắng, giữ dấu tiếng Việt. Bài 1.2 ôn danh sách, từ điển và vòng lặp.

## 🧩 Chọn vạch cắt

Đặt vạch vào “TS. An hướng dẫn học máy. Slide hơi khó đọc!”. Nếu cứ ngắt ở dấu chấm, tên người có bị tách khỏi câu? Nếu tìm “học máy”, bạn muốn mô hình thấy cả cụm hay hai mảnh “học”, “máy”?

## 💡 Trực giác

Một dòng chữ giống một cuộn nhãn dán có thể cắt nhiều cách. Kéo cắt theo khoảng trắng nhanh. Khi muốn dán nhãn cho cả cụm “học máy”, bạn cần giữ hai tiếng sát nhau.

## 📖 Ba đơn vị biểu diễn

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Sentence segmentation | Tách câu | Xác định ranh giới giữa các câu. | Cắt sau “dễ hiểu.” khi câu đã kết thúc. |
| Syllable | Âm tiết | Đơn vị phát âm, thường viết tách bằng khoảng trắng trong tiếng Việt. | “học sinh” có hai tiếng. |
| Word segmentation | Tách từ | Xác định nhóm tiếng tạo thành một từ theo quy ước. | Ghi `học_sinh` thành một đơn vị. |
| Token | Đơn vị đầu vào | Một mảnh chuỗi do bộ tách tạo ra. | `học` hoặc `học_sinh` tùy bộ tách. |
| Character | Ký tự | Trong ví dụ, lấy từng điểm mã sau NFC. | `ổ` trong “ổn”. |

### Đọc vị trí khớp

| Đơn vị | Biểu diễn của “học máy hay” | Truy vấn “học máy” | Cần để ý |
|---|---|---|---|
| Âm tiết | `học, máy, hay` | Tìm hai phần tử liền kề. | Khoảng trắng đứng cả giữa các tiếng của một từ. |
| Từ theo từ điển lớp học | `học_máy, hay` | Tìm một phần tử. | Từ điển sót cụm mới. |
| Ký tự | `h, ọ, c, _, m, á, y, _, h, a, y` | Tìm chuỗi con, trong bảng `_` biểu thị dấu cách. | Có thể khớp bên trong từ. |

Ví dụ tìm “an” trong “slide online và an tâm” ở văn bản viết thường. Tìm chuỗi con bắt “an” trong “an tâm”. Với chuỗi “bạn an toàn” sau bỏ dấu, “an” còn có thể khớp trong “ban”. So theo ranh giới token giảm loại khớp này. Một emoji như 👩‍💻 có thể nhìn như một ký tự nhưng dùng nhiều điểm mã.

Một bộ ghép từ đơn giản thử cụm dài nhất có sẵn từ trái sang phải. Cụm `học_máy` là quy ước của ví dụ này. Với “học sinh học máy”, cách ghép phụ thuộc từ điển và mục đích. Tên riêng như “An Bình” và cụm tiếng Anh như “machine learning” cần chính sách riêng về hoa thường và đơn vị. Trong NLP2, bộ tách token con có thể cắt một từ thành nhiều mảnh theo từ vựng của mô hình.

## 💻 Thực hành trên Colab

### Ô 1 – Tách câu bằng dấu

Đầu vào là câu tự tạo. Chạy trước để thấy ca tách nhầm.

```python
import re
import unicodedata as ud

raw = "TS. An hướng dẫn học máy. Slide hơi khó đọc!"
# Chỉ ngắt khi có khoảng trắng sau dấu kết câu.
sentences = re.split(r"(?<=[.!?])\s+", raw.strip())
print(sentences)
```

```text
['TS.', 'An hướng dẫn học máy.', 'Slide hơi khó đọc!']
```

### Ô 2 – So khớp ba đơn vị

Chạy sau Ô 1 để dùng `re` và `ud`. Ví dụ chỉ ghép cụm hai tiếng, với `[^\W_]` lấy ký tự thuộc nhóm chữ, số và loại dấu gạch dưới.

```python
lexicon = {("học", "máy"), ("học", "sinh")}

def syllables(text):
    return re.findall(r"[^\W_]+", ud.normalize("NFC", text.lower()))

def words(text):
    items = syllables(text)
    result = []
    i = 0
    while i < len(items):
        pair = tuple(items[i:i + 2])
        # Ưu tiên cụm hai tiếng nếu có trong từ điển.
        if pair in lexicon:
            result.append("_".join(pair))
            i += 2
        else:
            result.append(items[i])
            i += 1
    return result

def contains_sequence(items, query):
    return bool(query) and any(
        items[i:i + len(query)] == query for i in range(len(items))
    )

text = "học máy hay"
print(syllables(text), words(text))
print(contains_sequence(syllables(text), ["học", "máy"]))
print(contains_sequence(words(text), ["học_máy"]))
print(contains_sequence(list(text), list("học máy")))
```

```text
['học', 'máy', 'hay'] ['học_máy', 'hay']
True
True
True
```

## ⚠️ Lỗi thường gặp

- **Ngắt ở mọi dấu chấm.** “TS.” trở thành câu. Thêm ca kiểm thử cho viết tắt, số thập phân và địa chỉ web.
- **Cụm từ ghép qua dấu câu.** Bộ tách Ô 2 bỏ dấu, nên “học, máy” có thể bị ghép. Tách theo ranh giới dấu câu trước khi ghép nếu cần.
- **Hạ chữ trước khi kiểm tra tên.** “An Bình” mất gợi ý viết hoa. Lưu bản gốc khi tác vụ cần tên.
- **Dùng quy tắc khác lúc dự đoán.** Từ vựng chứa `học_máy` nhưng ứng dụng gửi hai token. Lưu cấu hình cùng mô hình.

## 🌍 Ứng dụng

- Tìm kiếm tài liệu dùng cụm từ để ưu tiên đúng thuật ngữ.
- Giáo dục tách câu phản hồi dài trước khi phân loại.
- Bán lẻ dùng các chuỗi ký tự ngắn để giảm ảnh hưởng của lỗi gõ.

## 📝 Tóm tắt

- Tách câu xác định ranh giới văn bản.
- Âm tiết, từ và ký tự tạo các đơn vị khớp khác nhau.
- Thử riêng tên, viết tắt và câu trộn ngôn ngữ.

```text
Văn bản → câu
  ├─ Âm tiết → cửa sổ nhiều tiếng
  ├─ Từ      → ghép theo từ điển
  └─ Ký tự   → so chuỗi con
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Tách câu tìm gì? A. Nhãn · B. Điểm F1 · C. Ranh giới câu · D. Seed
2. “học sinh” có mấy tiếng trong ví dụ? A. 2 · B. 1 · C. 3 · D. 0
3. Token phụ thuộc vào gì? A. Bộ nhớ · B. GPU · C. Tập test · D. Bộ tách và quy ước
4. Dấu gạch dưới trong `học_máy` báo gì? A. Thiếu dữ liệu · B. Hai tiếng được ghép · C. Nhãn · D. Kết câu

**Vận dụng**

5. `words("học sinh")` trả gì? A. `["học", "sinh"]` · B. `["sinh"]` · C. `["học_sinh"]` · D. `[]`
6. “TS. An đến.” cho mấy mảnh theo Ô 1? A. 3 · B. 1 · C. 0 · D. 2
7. Muốn tìm cả token `an` trong `ban` có nên dùng toán tử `in` trên chuỗi? A. Không, hãy so token · B. Có, luôn đúng · C. Có nếu thêm seed · D. Có nếu thêm test
8. Với “Slide dễ đọc”, giữ chữ hoa có thể giúp gì? A. Tính số lớp · B. Giữ một dấu hiệu tên hay đầu câu · C. Chia tập · D. Bỏ dấu thanh

**Phân tích**

9. Vì sao “học, máy” vẫn có thể thành một từ trong Ô 2? A. Do seed · B. Do NFC bỏ dấu phẩy · C. Do tập test · D. Dấu phẩy bị bỏ trước khi ghép
10. Dùng từ điển lúc train và chỉ tách khoảng trắng khi chạy dự đoán gây gì? A. Lệch biểu diễn · B. Cùng từ vựng luôn · C. Tự sửa cụm · D. Mô hình tự học lại

## 🛠️ Thực hành

1. **Cơ bản.** Chạy Ô 2 trên “học sinh học máy”. So danh sách trước và sau khi ghép.
2. **Trung bình.** Nạp [UIT-VSFC train](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](bai_nlp1.08_project_phan_loai_cam_xuc.md). Chọn 100 câu đầu và đếm số token theo hai cách. Gợi ý tính tổng chiều dài của các danh sách từ Ô 2.
3. **Thử thách.** Thiết kế kiểm thử cho văn bản lẫn tiếng Anh. Đạt khi bộ ca có tên riêng, từ ghép và viết tắt, kèm giải thích cách phân định.

```python
# TODO 1: In hai cách tách cho câu ví dụ.
# TODO 2: So tổng số token trên 100 dòng train.
# TODO 3: Viết bảng câu, đơn vị dự kiến và lỗi quan sát.
cases = []
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Một token là gì? | Một đơn vị do bộ tách tạo ra. |
| Khoảng trắng tiếng Việt ngăn cách gì? | Thường ngăn các tiếng. |
| Dấu chấm nào dễ làm hỏng tách câu? | Dấu trong viết tắt như “TS.”. |
| Khớp chuỗi con có lỗi gì? | Có thể khớp giữa token khác. |
| Vì sao lưu cấu hình bộ tách? | Để huấn luyện và suy luận dùng cùng biểu diễn. |

## 🚀 Sang bài sau

Nếu một câu và một biến thể tách từ tương tự nằm ở hai tập, điểm chấm thay đổi ra sao? [NLP1.4](bai_nlp1.04_kiem_tra_nhan_va_chia_tap.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **C.** Tách câu tìm điểm ngắt. A là đích, B là thước đo, D điều khiển ngẫu nhiên.
2. **A.** “học” và “sinh” là hai tiếng. B đếm theo từ ghép, C và D sai số.
3. **D.** Quy tắc quyết định đơn vị. A, B là tài nguyên và C là dữ liệu đánh giá.
4. **B.** Gạch dưới ghi một cụm đã ghép. A là trạng thái dữ liệu, C là đích, D là ranh giới câu.
5. **C.** Cụm có trong từ điển. A là dạng âm tiết, B mất “học”, D chỉ có thể nếu thiếu token.
6. **D.** Có hai mảnh. B cần xử lý viết tắt, A và C sai số.
7. **A.** Chuỗi con có thể khớp trong từ. B bỏ qua lỗi đó, C và D không đổi phép so.
8. **B.** Chữ hoa giữ gợi ý vị trí và tên. A, C và D là việc khác.
9. **D.** Regex loại dấu phẩy khỏi danh sách. A không dùng ở đây, B nhầm NFC, C không tham gia.
10. **A.** Đặc trưng lúc dự đoán lệch cách học. B bỏ qua khác biệt, C và D không tự xảy ra.

### Lời giải thực hành

1. Dạng âm tiết là `["học", "sinh", "học", "máy"]`. Dạng từ là `["học_sinh", "học_máy"]`.
2. Chạy đoạn dưới sau khi có `source` và Ô 2. Tổng số từ ghép theo quy ước nhỏ hơn hoặc bằng tổng số âm tiết.
3. Với “TS. An Bình dạy machine learning.”, kiểm thử một câu, một tên riêng hai tiếng và một cụm tiếng Anh. Ghi riêng thứ tự xử lý viết tắt, tên và ghép cụm.

```python
texts = source["train"]["sentence"][:100]
print(sum(len(syllables(x)) for x in texts))
print(sum(len(words(x)) for x in texts))
```
