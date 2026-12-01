# Bài NLP3.5 – Trích xuất trường và quan hệ

Bài học kéo dài **2 buổi**. Buổi 1 đặc tả trường và tìm bằng chứng. Buổi 2 kiểm tra ràng buộc và chấm đầu ra.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Định nghĩa lược đồ cho tin nhắn giao hàng.
- Trích xuất ba trường, lưu vị trí nguồn và biểu diễn trường thiếu hay mơ hồ.
- Phân biệt trích xuất trường với trích xuất quan hệ.
- Tính micro-precision, micro-recall và micro-F1 theo cặp trường–giá trị.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP3.4](bai_nlp3.04_nhan_dien_thuc_the_va_gan_nhan_chuoi.md) tìm loại và biên thực thể.
- [NLP1.1](../giai_doan_nlp1/bai_nlp1.01_bai_toan_nguon_du_lieu_va_nhan.md) hướng dẫn đặc tả nhãn và ví dụ khó.

## 🧩 Kiểm tra một tin nhắn trong 30 giây

Đọc “Đơn DH1234 giao ngày 04/09/2026, thu hộ 125.000 đ”. Viết mã, ngày và tiền theo kiểu dữ liệu bạn muốn dùng trong bảng tính. Sau đó thử “DH1234 đổi sang DH1235, tiền báo sau”. Nếu quy trình chỉ cho phép chọn một ứng viên khác biệt, những ô nào có đủ căn cứ để điền?

## 💡 Trực giác

Một nhân viên nhập liệu gạch chân chứng cứ, đổi số và ngày sang dạng chuẩn rồi để trống ô chưa rõ. Nếu tin nhắn có hai ứng viên, người đó cần một quy tắc đã thống nhất trước hoặc ghi nhận mơ hồ để đối chiếu.

## 📖 Đặc tả trường và kiểm tra ràng buộc

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Field extraction | Trích xuất trường | Tìm tiền thu hộ từ tin nhắn. |
| Schema | Lược đồ đầu ra | Tên trường, kiểu giá trị và logic ô trống. |
| Source span | Đoạn bằng chứng | Khoảng ký tự trỏ tới “125.000 đ”. |
| Validation | Kiểm tra ràng buộc | Loại ngày 31/02 hoặc tiền âm. |
| Relation extraction | Trích xuất quan hệ | Tìm bộ (DH1234, giao_tại, Quận 3). |

Bài này chọn trích xuất trường cho một đơn mỗi tin. Nếu một tin chứa nhiều đơn, bài toán quan hệ còn cần gắn khoản tiền với đúng đơn. Nhãn thực thể tìm hai đầu. Nhãn quan hệ cho biết chúng nối với nhau như thế nào.

| Trường | Dạng chuẩn và quy tắc |
|---|---|
| `order_id` | Chuỗi `DH` theo sau đúng bốn chữ số, nhận cả chữ thường. |
| `delivery_date` | ISO `YYYY-MM-DD`, nhận từ cụm “giao ngày DD/MM/YYYY”. |
| `cod_vnd` | Số nguyên đồng không âm, nhận từ “thu hộ … đ” hoặc “thu hộ … đồng”. |

Khi thiếu, không có ứng viên hợp lệ hoặc có nhiều giá trị chuẩn khác nhau, trả `None` và ghi lý do. Khi cùng một giá trị lặp lại, giữ chứng cứ hợp lệ đầu tiên. `[start, end)` là khoảng gồm ký tự `start` và dừng ngay trước `end`. Ví dụ khoảng `[0, 2)` trên “DH1234” trả “DH”. Mã giữ nguyên văn bản nguồn để dùng mốc ký tự trực tiếp.

### Tính tay điểm theo trường

Một cặp trường và giá trị khớp là TP. Giá trị thừa là FP, giá trị bỏ sót là FN. Ví dụ, mã đúng, ngày sai và tiền thiếu cho TP=1, FP=1, FN=2. Precision `TP/(TP+FP)` bằng 1/2, recall `TP/(TP+FN)` bằng 1/3, F1 `2TP/(2TP+FP+FN)` bằng 2/5. Các tỷ lệ không có đơn vị. Cộng số đếm qua từng bản ghi trước khi chia gọi là **micro-average (trung bình gộp)**. Một ngày sai góp một FP và một FN vì hai cặp giá trị khác nhau.

## 💻 Thực hành trên Colab

Các ô chính chỉ dùng thư viện chuẩn Python và tin nhắn tự tạo theo thứ tự cố định. Quy tắc tìm tiền giả định thông báo khẳng định theo mẫu đã nêu. Bài 3 kiểm tra thêm ca phủ định khi gắn tiền với từng đơn.

### Ô 1 – Khai báo ví dụ và mẫu

Chạy đầu tiên. Kết quả dự kiến có ba tin nhắn.

```python
import re
from datetime import date

examples = [
    ("Đơn DH1234 giao ngày 04/09/2026, thu hộ 125.000 đ.",
     {"order_id": "DH1234", "delivery_date": "2026-09-04", "cod_vnd": 125000}),
    ("DH4321 giao ngày 31/02/2026, thu hộ chưa rõ.",
     {"order_id": "DH4321", "delivery_date": None, "cod_vnd": None}),
    ("Đổi DH0001 sang DH0002, thu hộ 0 đồng.",
     {"order_id": None, "delivery_date": None, "cod_vnd": 0}),
]
patterns = {
    "order_id": r"(?<!\w)(DH[0-9]{4})(?!\w)",
    "delivery_date": r"giao ngày +([0-9]{2}/[0-9]{2}/[0-9]{4})(?![0-9])",
    "cod_vnd": (
        r"thu hộ +([0-9]{1,3}(?:[.][0-9]{3})+|[0-9]+) +(đồng|đ)(?!\w)"
    ),
}
print("Số tin nhắn:", len(examples))
```

```text
Số tin nhắn: 3
```

### Ô 2 – Trích xuất, chuẩn hóa và giữ chứng cứ

Sau Ô 1, kiểm tra lịch và chuyển tiền về số nguyên đồng. Với tiền, chứng cứ gồm cả số và đơn vị.

```python
def canonical(field, value):
    if field == "delivery_date":
        day, month, year = map(int, value.split("/"))
        return date(year, month, day).isoformat()
    if field == "cod_vnd":
        return int(value.replace(".", ""))
    return value.upper()

def extract(text):
    result, evidence, reasons = {}, {}, {}
    for field, pattern in patterns.items():
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        values = {}
        for match in matches:
            try:
                value = canonical(field, match.group(1))
            except ValueError:
                continue
            end_group = 2 if field == "cod_vnd" else 1
            values.setdefault(value, (match.start(1), match.end(end_group)))

        # Chỉ chấp nhận một giá trị chuẩn khác biệt.
        if len(values) == 1:
            value, (start, end) = next(iter(values.items()))
            result[field] = value
            evidence[field] = (start, end, text[start:end])
        else:
            result[field] = None
            reasons[field] = (
                "ambiguous" if values else "invalid" if matches else "missing"
            )
    return result, evidence, reasons

for text, _ in examples:
    values, evidence, reasons = extract(text)
    print(values)
    print("Chứng cứ:", evidence, "| Lý do:", reasons)
```

```text
{'order_id': 'DH1234', 'delivery_date': '2026-09-04', 'cod_vnd': 125000}
```

Mẫu thứ hai có ngày `invalid`. Mẫu thứ ba có mã `ambiguous` và tiền bằng 0. `missing` cho biết quy tắc chưa phát hiện chuỗi ứng viên. Nếu muốn phân biệt mọi lỗi định dạng, cần mở rộng bước tìm ứng viên.

### Ô 3 – Chấm theo trường

Sau Ô 2, chấm ba mẫu đúng, rồi thử một đầu ra có ngày sai và tiền thiếu. Luôn dùng `is not None` để giữ số 0.

```python
def field_pairs(row):
    return {(name, value) for name, value in row.items() if value is not None}

def micro_fields(gold, predictions):
    tp, fp, fn = 0, 0, 0
    for expected, actual in zip(gold, predictions, strict=True):
        a, b = field_pairs(expected), field_pairs(actual)
        tp += len(a & b)
        fp += len(b - a)
        fn += len(a - b)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return tp, fp, fn, precision, recall, f1

gold = [target for _, target in examples]
predictions = [extract(text)[0] for text, _ in examples]
print(micro_fields(gold, predictions))

error = dict(order_id="DH1234", delivery_date="2026-09-05", cod_vnd=None)
print(micro_fields(gold[:1], [error]))
```

```text
(5, 0, 0, 1.0, 1.0, 1.0)
(1, 1, 2, 0.5, 0.3333333333333333, 0.4)
```

Khi không có mẫu dương ở cả hai bên, hàm quy ước điểm là 0. Báo số đếm gốc để người đọc biết trường đó chưa được kiểm tra trong tập mẫu.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Số 0 biến thành thiếu | So bằng `is None` và kiểm tra riêng giá trị 0. |
| Offset dịch sau chuẩn hóa | Giữ nguyên bản gốc hoặc lưu ánh xạ ký tự. |
| JSON hợp lệ nhưng giá trị sai | Chấm cặp trường–giá trị và kiểm tra chứng cứ. |
| Chọn nhầm mã cũ khi có sửa đơn | Ghi mơ hồ theo schema hoặc đặc tả vai trò mã rồi đánh giá riêng. |

## 🌍 Ứng dụng thực tế

- **Logistics.** Điền mã kiện và tiền thu hộ vào biểu mẫu.
- **Kế toán.** Trích kỳ thanh toán, số tiền và đơn vị từ thông báo.
- **Hỗ trợ kỹ thuật.** Nối mã lỗi với thiết bị hoặc phiên bản được nhắc tới.

## 📝 Tóm tắt

- Chốt tên trường, kiểu, đơn vị và quy tắc thiếu giá trị.
- Lưu đoạn nguồn để đọc lại từng quyết định.
- Đếm TP, FP, FN theo cặp trường–giá trị và đọc lỗi từng trường.

```text
Schema → ứng viên → kiểm tra → chuẩn hóa → chấm theo trường
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Field extraction trả gì?
   A. Giá trị theo tên trường · B. Toàn bộ logits · C. Số token · D. Mọi từ

2. Thiếu ngày giao lưu gì?
   A. Ngày hiện tại · B. 0 · C. null · D. Ngày bất kỳ

3. Source span trỏ tới gì?
   A. Kiểu dữ liệu · B. Vị trí chứng cứ · C. Chỉ số lớp · D. Thời gian chạy

4. Ví dụ relation triple là gì?
   A. Quận 3 · B. Mã đơn · C. 140000 · D. (DH1234, giao_tại, Quận 3)

### Vận dụng

5. Mã đúng, ngày sai, tiền thiếu. Nếu nhãn thật đủ ba trường thì TP/FP/FN là gì?
   A. 1/1/2 · B. 1/0/2 · C. 2/1/1 · D. 1/2/0

6. 125.000 đ lưu thế nào?
   A. 125 · B. 125000 · C. 125.000 đ · D. 0,125

7. Ngày 31/02/2026 được phát hiện ở đâu?
   A. Đếm token · B. Softmax · C. Kiểm tra lịch · D. Lấy ngày máy tính

8. Cả dự đoán và nhãn đều thiếu tiền. Cộng gì vào micro-F1?
   A. Một TP · B. Một FP · C. Một FN · D. Không cộng cả ba

### Phân tích

9. Hai mã đơn hợp lệ trong câu. Theo schema của bài nên làm gì?
   A. Lấy mã đầu · B. Trả None và ghi mơ hồ · C. Nối hai mã · D. Xóa câu khỏi test

10. JSON hợp lệ nhưng nhiều số tiền sai. Cần xem gì?
   A. Độ dài token · B. Tốc độ GPU · C. Chỉ cú pháp · D. Độ đúng giá trị và chứng cứ

## 🛠️ Thực hành

### Bài 1 – Số 0 và trường thiếu

Sau Ô 3, dùng hai tin nhắn dưới đây. Gọi `extract`, in giá trị, chứng cứ và lý do của trường tiền. Đối chiếu số 0 với giá trị thiếu.

```python
texts = ["DH3471 thu hộ 0 đ.", "DH3472 thu hộ chưa rõ."]
# TODO: So ba đầu ra của trường cod_vnd.
```

### Bài 2 – Đổi miền với phản hồi thật

Nạp validation từ Ô 1 của [NLP3.1](bai_nlp3.01_hugging_face_suy_luan_theo_lo.md) trong cùng notebook với các ô bài này. Gán nhãn tay trường `lecturer_code`, mã theo mẫu `wzjwz` và chữ số. Dùng 10 câu đầu nói về “thầy” hoặc “cô”. Nếu chỉ gặp trường thiếu, tìm thêm ví dụ có mã để thử. [Thẻ UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

```python
practice = []  # TODO: Chọn câu và ghi nhãn tay.
# TODO: Trích mã duy nhất rồi chấm bằng micro_fields.
```

### Bài 3 – Nhiều đơn cùng tin nhắn

Thiết kế hệ trả quan hệ đơn–tiền. Nộp schema, bốn tin nhắn có nhãn, kết quả đánh giá và quyết định trong ca mơ hồ. Có ít nhất một câu phủ định.

```python
tickets = []  # TODO: Tạo các ví dụ nhiều đơn.
# TODO: Trích và chấm các bộ ba quan hệ.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| TP ở bài này là gì? | Cặp trường–giá trị đúng. |
| None và 0 khác thế nào? | Thiếu và số tiền bằng 0. |
| Offset end có được lấy không? | Dừng trước end. |
| Vì sao kiểm tra lịch? | Regex nhận được ngày không tồn tại. |
| Quan hệ bổ sung gì cho NER? | Cách hai thực thể nối với nhau. |

## 🚀 Sang bài tiếp theo

[NLP3.6](bai_nlp3.06_hoi_dap_trich_xuat_va_doc_hieu.md) chọn đoạn bằng chứng theo câu hỏi. Nếu một đoạn có hai ngày, mô hình biết nên trả ngày nào nhờ thông tin gì?

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Trích xuất trả giá trị có kiểu. B là điểm trung gian, C là độ dài, D là đầu vào.
2. **C.** Null đánh dấu thiếu. A, B, D giả định một giá trị.
3. **B.** Span giữ hai mốc trong văn bản. A thuộc schema, C thuộc phân loại, D thuộc đo hiệu năng.
4. **D.** D có hai đầu và tên quan hệ. A, B, C là giá trị hoặc tên trường.
5. **A.** Ngày sai tạo cả FP và FN, tiền thiếu thêm FN. B bỏ FP, C và D đếm sai.
6. **B.** B là số nguyên đồng. A, C, D sai giá trị hoặc kiểu.
7. **C.** C kiểm tra ngày hợp lệ. A, B, D thuộc phép tính khác.
8. **D.** Không có cặp trường–giá trị. A, B, C đều tăng sai số đếm.
9. **B.** B tuân đúng quy tắc. A, C chọn thiếu căn cứ, D đổi phạm vi đánh giá.
10. **D.** D trực tiếp kiểm tra nội dung. A, B, C có thể ổn dù giá trị sai.

### Lời giải thực hành

```python
for text in ["DH3471 thu hộ 0 đ.", "DH3472 thu hộ chưa rõ."]:
    result, evidence, reasons = extract(text)
    print(result["cod_vnd"], evidence.get("cod_vnd"), reasons.get("cod_vnd"))

def extract_code(text):
    found = set(re.findall(r"(?<!\w)wzjwz[0-9]+(?!\w)", text.casefold()))
    return {"lecturer_code": next(iter(found)) if len(found) == 1 else None}

def score_codes(sentences, hand_labels):
    expected = [{"lecturer_code": code} for code in hand_labels]
    return micro_fields(expected, [extract_code(text) for text in sentences])

def extract_relations(text):
    relations = set()
    # Chỉ nhận mệnh đề khẳng định có đúng dạng đã đặc tả.
    pattern = r"(DH[0-9]{4}) thu hộ ([0-9]+) đ"
    for clause in text.split(";"):
        match = re.fullmatch(pattern, clause.strip().rstrip("."))
        if match:
            order, amount = match.groups()
            relations.add((order, "thu_hộ", int(amount)))
    return relations

tickets = [
    ("DH3471 thu hộ 0 đ; DH3472 thu hộ 20000 đ.",
     {("DH3471", "thu_hộ", 0), ("DH3472", "thu_hộ", 20000)}),
    ("DH3471 không thu hộ 50 đ.", set()),
    ("DH3471 hoặc DH3472 thu hộ 20 đ.", set()),
    ("DH3472 thu hộ 40 đ.", {("DH3472", "thu_hộ", 40)}),
]
print(micro_fields(
    [{item: True for item in gold} for _, gold in tickets],
    [{item: True for item in extract_relations(text)} for text, _ in tickets],
))
```

Bài 1 lần lượt trả 0 và None. Bài 3 giới hạn mẫu vào mệnh đề khẳng định tách bằng dấu chấm phẩy. Bộ kiểm thử cho ba quan hệ đúng. Để hỗ trợ dạng tiền có dấu phân cách hàng nghìn, bổ sung quy tắc và mẫu kiểm thử.

### Đối chiếu nhãn tay cho Bài 2

Sau khi nạp `validation` từ NLP3.1, dùng 10 dòng đầu đáp ứng điều kiện và hai dòng có mã để kiểm tra trường dương. Các chỉ số dưới đây áp dụng cho phiên bản dữ liệu đã ghim ở bài đó.

```python
indices = [14, 15, 17, 20, 24, 25, 26, 30, 31, 32, 442, 468]
hand_labels = [None] * 10 + ["wzjwz288", "wzjwz306"]
sentences = [validation[i]["sentence"] for i in indices]
print(score_codes(sentences, hand_labels))
```

Hai dòng có mã tạo hai TP. Các dòng thiếu mã giúp thử đặc hiệu của quy tắc, kể cả khi không góp vào mẫu số F1. Điểm trên 12 câu chỉ minh họa cơ chế chấm.
