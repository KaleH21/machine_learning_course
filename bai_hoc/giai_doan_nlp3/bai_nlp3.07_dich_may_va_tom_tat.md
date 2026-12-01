# Bài NLP3.7 – Dịch máy và tóm tắt

Bài học kéo dài **2 buổi**. Buổi 1 chạy dịch Anh–Việt và đo chrF. Buổi 2 tóm tắt tiếng Việt, đo ROUGE và kiểm tra độ đúng theo nguồn.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Dùng hai checkpoint encoder–decoder đúng tác vụ.
- Đặt ngân sách cho đầu vào và số token sinh.
- Tính chrF cho dịch và ROUGE-L cho tóm tắt.
- Kiểm tra tên riêng, phủ định và số liệu trong đầu ra.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP2.6](../giai_doan_nlp2/bai_nlp2.06_encoder_decoder.md) giải thích encoder–decoder.
- [NLP2.7](../giai_doan_nlp2/bai_nlp2.07_sinh_van_ban_va_giai_ma.md) giới thiệu beam search và quy tắc dừng.
- [NLP3.6](bai_nlp3.06_hoi_dap_trich_xuat_va_doc_hieu.md) dùng một hoặc nhiều đầu ra tham chiếu.

## 🧩 Làm biên tập viên trong một lượt

Bạn nhận thông báo “Phòng đọc số 2 mở lại ngày 12/9 và không thu phí”. Một bản tóm tắt viết “Phòng đọc mở lại ngày 12/9”. Bản khác viết “Phòng đọc số 2 mở lại và thu phí”. Hãy chọn bản ít gây hiểu lầm hơn, rồi ghi ba chi tiết bạn muốn kiểm tra tự động hoặc bằng tay.

## 💡 Trực giác

Người dịch viết lại nội dung bằng ngôn ngữ khác. Người tóm tắt chọn thông tin chính và có thể viết lại cho ngắn hơn. Cả hai cần giữ đúng bản chất sự kiện. Kiểm tra phần chữ trùng giống so hai bản nháp. Đọc lại tên, phủ định và số liệu giúp phát hiện lỗi làm đổi nghĩa.

## 📖 Hai tác vụ sinh và hai cách đo

### 📌 Thuật ngữ

| Tiếng Anh | Tiếng Việt | Ví dụ |
|---|---|---|
| Machine translation | Dịch máy | Đổi thông báo tiếng Anh sang tiếng Việt. |
| Abstractive summarization | Tóm tắt sinh | Viết câu ngắn mới từ nhiều câu nguồn. |
| Reference | Văn bản tham chiếu | Bản dịch người viết dùng để chấm. |
| chrF | F-score n-gram ký tự | Đo độ trùng cụm ký tự giữa hai bản dịch. |
| ROUGE-L | Điểm dãy con chung dài nhất | Đo đơn vị chung theo đúng thứ tự dù nằm rời nhau. |
| Faithfulness | Độ đúng theo nguồn | Giữ “không thu phí” khi nguồn nói miễn phí. |

**chrF** tổng hợp tỷ lệ đúng và tỷ lệ bao phủ cho nhiều bậc n-gram ký tự. Trong ví dụ ký tự đơn, dự đoán “ab” và tham chiếu “abc” cho precision `P = 2/2 = 1`, recall `R = 2/3`. Với `β = 2`, công thức `(1 + β²)PR / (β²P + R)` cho khoảng 0,714. `β` mô tả độ nhấn vào recall. SacreBLEU trả điểm trên thang 0–100. Mã chính dùng sáu bậc ký tự và mặc định bỏ khoảng trắng.

**ROUGE-L** dùng **longest common subsequence (dãy con chung dài nhất)** giữ thứ tự. “mở lúc 8” và “mở lúc 9” có dãy “mở lúc” dài hai đơn vị. Precision và recall đều là 2/3, nên F1 bằng 2/3. Bài tách từ theo chuỗi ký tự chữ/số Unicode, giữ dấu tiếng Việt. Do đó “thư viện” là hai đơn vị khoảng trắng trong cách chấm này. Báo quy tắc tách cùng kết quả. [Bài báo chrF](https://aclanthology.org/W15-3049/) · [Bài báo ROUGE](https://aclanthology.org/W04-1013/)

Cả hai điểm đo độ trùng văn bản. Đọc thủ công nguồn, đầu ra và tham chiếu để tìm tên bịa, đảo phủ định, số sai hoặc thông tin quan trọng bị bỏ. Ghi riêng lỗi thực tế và lỗi khác cách diễn đạt.

## 💻 Thực hành trên Colab

Chạy trên CPU hoặc GPU. Lần đầu cần mạng để tải hai checkpoint, tổng dung lượng khoảng 1,3 GB. Dữ liệu ví dụ do bài tự tạo. Dùng giải mã chùm không sampling, giữ thứ tự mẫu và ghi phiên bản. Thiết bị có thể làm khác điểm khi điểm các chùm rất sát nhau.

### Ô 0 – Cài thư viện

Dùng PyTorch từ 2.6 để nạp các tệp trọng số của hai phiên bản đã ghim.

```python
%pip install -q "transformers==4.57.6" "sentencepiece==0.2.0" "sacremoses==0.1.1"
%pip install -q "sacrebleu==2.5.1" "rouge-score==0.1.2" "datasets==4.5.0"
```

### Ô 1 – Tạo ví dụ và hàm sinh

Sau Ô 0, chuẩn bị hai câu Anh–Việt và hai thông báo tiếng Việt. Mỗi tham chiếu là một cách diễn đạt hợp lệ. Hàm sinh in shape của lô đầu vào và đầu ra, sử dụng ngân sách tách riêng.

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

translations = [
    ("The library opens at 8 a.m. on Monday.",
     "Thư viện mở cửa lúc 8 giờ sáng thứ Hai."),
    ("Students do not pay a fee to visit Hoa Sen Museum.",
     "Sinh viên không mất phí khi tham quan Bảo tàng Hoa Sen."),
]
articles = [
    [
        "Thư viện Hoa Sen sẽ mở lại phòng đọc số 2 vào ngày 12/9.",
        "Sinh viên không phải trả phí khi sử dụng phòng đọc.",
        "Khu vực mượn sách ở tầng một vẫn hoạt động như thường lệ.",
    ],
    [
        "Trường Đông Sơn chuyển buổi tư vấn sang ngày 18/9.",
        "Buổi tư vấn bắt đầu lúc 14 giờ ở phòng B12.",
        "Sinh viên đã đăng ký giữ nguyên chỗ.",
    ],
]
summaries = [
    "Thư viện Hoa Sen mở lại phòng đọc số 2 ngày 12/9 và không thu phí.",
    "Trường Đông Sơn tổ chức tư vấn lúc 14 giờ ngày 18/9 tại phòng B12.",
]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_seq2seq(repo, revision):
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo, revision=revision)
    return tok, model.to(device).eval()

@torch.inference_mode()
def generate_texts(texts, tok, model, new_tokens=64, beams=4):
    batch = tok(
        texts, padding=True, truncation=True, max_length=256,
        return_tensors="pt",
    ).to(device)
    output_ids = model.generate(
        **batch, max_new_tokens=new_tokens, num_beams=beams, do_sample=False
    )
    print("Shape:", tuple(batch["input_ids"].shape), tuple(output_ids.shape))
    return tok.batch_decode(output_ids, skip_special_tokens=True)
```

Ô này tạo biến và định nghĩa hàm. Khi chạy hàm, chiều đầu ở hai shape bằng số mẫu.

### Ô 2 – Dịch Anh sang Việt và chấm chrF

Sau Ô 1, thêm tiền tố chọn tiếng Việt chữ Quốc ngữ theo bộ từ vựng Marian. Hàm `corpus_score` nhận các dự đoán và một danh sách chứa dãy tham chiếu tương ứng.

```python
from sacrebleu.metrics import CHRF

MT_ID = "Helsinki-NLP/opus-mt-en-vi"
MT_REV = "989c9fb9ec63987901022baf0182dcec3e149be6"
mt_tok, mt_model = load_seq2seq(MT_ID, MT_REV)
src, refs = zip(*translations)
mt_pred = generate_texts([">>vie<< " + text for text in src], mt_tok, mt_model)
chrf = CHRF()
print("chrF:", round(chrf.corpus_score(mt_pred, [list(refs)]).score, 2))
print("Cấu hình:", chrf.get_signature())
for source, pred, ref in zip(src, mt_pred, refs, strict=True):
    print("Nguồn:", source, "| Dự đoán:", pred, "| Tham chiếu:", ref)
```

Kết quả mẫu trên CPU có chrF corpus là 63,13. Hai bản dịch giữ được “8 giờ sáng” và “không trả phí”. Bản thứ hai dùng “học sinh” trong khi tham chiếu dùng “sinh viên”. Hãy quyết định cách dịch theo đối tượng được nhắc tới.

```text
Shape: (2, 15) (2, 16)
chrF: 63.13
```

[Thẻ OPUS-MT en–vi](https://huggingface.co/Helsinki-NLP/opus-mt-en-vi)

### Ô 3 – Tóm tắt tiếng Việt và so mốc câu đầu

Sau Ô 1, dùng ViT5 đã tinh chỉnh tóm tắt tin tiếng Việt. Đưa đoạn văn trực tiếp vào tokenizer. Dùng ROUGE-L F1 trung bình theo văn bản để so với mốc lấy câu đầu. Nếu bộ nhớ GPU hạn chế, chuyển `mt_model` về CPU trước khi nạp ViT5.

```python
import re
from statistics import mean
from unicodedata import normalize
from rouge_score.rouge_scorer import RougeScorer

class VietnameseUnits:
    def tokenize(self, text):
        return re.findall(r"[^\W_]+", normalize("NFC", text).casefold())

rouge = RougeScorer(["rougeL"], tokenizer=VietnameseUnits())

def mean_rouge(references, predictions):
    return mean(
        rouge.score(ref, pred)["rougeL"].fmeasure
        for ref, pred in zip(references, predictions, strict=True)
    )

SUM_ID = "VietAI/vit5-base-vietnews-summarization"
SUM_REV = "a54febd011c0a39ce49ceacd9225e63ef3a73ad3"
sum_tok, sum_model = load_seq2seq(SUM_ID, SUM_REV)
documents = [" ".join(sentences) for sentences in articles]
sum_pred = generate_texts(documents, sum_tok, sum_model)
lead = [sentences[0] for sentences in articles]
print("ROUGE-L câu đầu:", round(mean_rouge(summaries, lead), 3))
print("ROUGE-L ViT5:", round(mean_rouge(summaries, sum_pred), 3))
for source, pred, ref in zip(documents, sum_pred, summaries, strict=True):
    print("Nguồn:", source, "| Dự đoán:", pred, "| Tham chiếu:", ref)
```

Kết quả mẫu trên CPU với hai văn bản minh họa.

```text
Shape: (2, 45) (2, 33)
ROUGE-L câu đầu: 0.703
ROUGE-L ViT5: 0.43
```

ViT5 bỏ chi tiết miễn phí ở mẫu đầu. Ở mẫu hai, nó sinh một tên trường khác và đổi ngày từ 18/9 thành 15/8. Hai văn bản thông báo tự tạo giúp kiểm tra những lỗi đó trước khi thử trên tập lớn hơn. [Thẻ ViT5 VietNews](https://huggingface.co/VietAI/vit5-base-vietnews-summarization)

### Ô 4 – Lập bảng kiểm tra theo nghĩa

Sau Ô 2 và Ô 3, chọn các chi tiết cần đối chiếu. Mã tìm chuỗi gần đúng để nhắc người đọc rà lại. Kiểm tra thủ công các cách viết tương đương như “tám giờ” và “8 giờ”.

```python
critical = [
    ("dịch", 0, ["8", "thứ hai"]),
    ("dịch", 1, ["không", "hoa sen"]),
    ("tóm tắt", 0, ["hoa sen", "12/9", "không"]),
    ("tóm tắt", 1, ["đông sơn", "18/9", "14", "b12"]),
]
predictions = {"dịch": mt_pred, "tóm tắt": sum_pred}
for task, index, expected in critical:
    text = predictions[task][index].casefold()
    review = [item for item in expected if item not in text]
    print(task, index, "cần đọc lại:", review)
```

Dự kiến bốn dòng. Đánh dấu với mỗi chi tiết một trong ba trạng thái. Giữ đúng, bỏ sót hoặc sai. Một mục không vào danh sách rà có thể vẫn sai nghĩa, chẳng hạn chữ “không” xuất hiện ở mệnh đề khác.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách sửa |
|---|---|
| Bản dịch ra sai ngôn ngữ hoặc hệ chữ | Kiểm tra chiều dịch và mã ngôn ngữ ở thẻ mô hình. |
| Đầu ra dừng nửa câu | Đọc độ dài sinh và ngân sách đầu vào trước khi thay tham số. |
| Điểm ROUGE thấp với bản diễn đạt đúng | Đọc nguồn và kiểm tra biến thể từ ngữ; báo thêm nhận xét theo nghĩa. |
| Điểm cao nhưng số hoặc tên sai | Duyệt nhóm tên riêng, phủ định và số liệu theo danh sách kiểm tra. |

## 🌍 Ứng dụng thực tế

- **Du lịch.** Dịch thông tin giờ mở cửa và phí vé.
- **Giáo dục.** Tóm tắt thông báo dời lịch, giữ ngày, giờ và phòng.
- **Biên tập tin.** Rà tên riêng và số liệu trước khi công bố bản rút gọn.

## 📝 Tóm tắt

- Encoder–decoder sinh đầu ra với giới hạn token riêng.
- Dịch chấm chrF và tóm tắt chấm ROUGE-L trên tham chiếu cùng thứ tự.
- Đọc nguồn để kiểm tra tên riêng, phủ định, số liệu và nội dung bỏ sót.

```text
Nguồn → tokenizer → encoder–decoder → đầu ra → điểm + kiểm tra theo nguồn
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Dịch máy tạo gì?
   A. Một nhãn · B. Văn bản ở ngôn ngữ đích · C. Chỉ số từ · D. Mã đơn

2. chrF dựa trên đơn vị nào?
   A. Token đặc biệt · B. Thực thể có tên · C. N-gram ký tự · D. Độ trễ

3. ROUGE-L dùng gì?
   A. Dãy con chung dài nhất · B. ID đầu vào · C. Độ dài batch · D. Tỷ lệ đệm

4. Tham số nào giới hạn token mới khi sinh?
   A. input_ids · B. max_length của tokenizer · C. attention_mask · D. max_new_tokens

### Vận dụng

5. Tham chiếu 'mở lúc 8', đầu ra 'mở lúc 9'. Kiểm tra gì?
   A. Chỉ độ dài · B. Độ đúng số 8 theo nguồn · C. Số token đệm · D. Chỉ số EOS

6. ROUGE-L có dãy chung dài 2, hai chuỗi dài 3. F1 bao nhiêu?
   A. Khoảng 0,667 · B. 1 · C. 0,5 · D. 0

7. Tính chrF corpus với hai dự đoán và một tham chiếu mỗi mẫu. Truyền sao?
   A. Hai cột dự đoán · B. Một chuỗi ghép · C. Danh sách dự đoán và danh sách chứa một dãy tham chiếu · D. Danh sách ID

8. Bản tóm tắt nói có thu phí trong khi nguồn nói không thu phí. Nhóm lỗi nào?
   A. Đệm · B. Ngôn ngữ đích · C. Không có lỗi · D. Đảo phủ định

### Phân tích

9. Hai bản diễn đạt cùng ý bằng từ khác. Vì sao điểm trùng có thể thấp?
   A. Ít đơn vị bề mặt chung · B. Tập chia bị đổi · C. Có EOS · D. GPU nhanh

10. Bản tóm tắt ROUGE cao nhưng đổi tên địa điểm. Kết luận nào phù hợp?
   A. Chấp nhận vì ROUGE cao · B. Bỏ đọc nguồn · C. Ghi lỗi thực thể và dùng tiêu chí đúng nguồn riêng · D. Tăng seed

## 🛠️ Thực hành

### Bài 1 – Tính tay rồi kiểm tra

Tính chrF ký tự đơn cho “ab” và “abc”, rồi dùng thư viện. Tính ROUGE-L cho “mở lúc 8” và “mở lúc 9”, rồi đối chiếu bằng scorer ở Ô 3.

```python
prediction, reference = "ab", "abc"
# TODO: Đặt char_order=1 và đọc thang 0–100.
# TODO: Chấm ROUGE-L với hai cụm giờ mở cửa.
```

### Bài 2 – Dịch trên dữ liệu song song thật

Lấy tám cặp đầu của tập validation Anh–Việt trong OPUS-100. Giữ thứ tự giữa câu nguồn và tham chiếu. Gợi ý. Mỗi hàng có trường `translation` chứa chuỗi `en` và `vi`. Nếu gặp số liệu, đọc đối chiếu từng cặp. Đây là phép thử trên tám mẫu thật, dùng để thực hành chấm. [Thẻ OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100)

```python
from datasets import load_dataset
# TODO: Nạp tệp validation en-vi, chạy Marian và chấm chrF corpus.
```

### Bài 3 – So hai cách tóm tắt

Trên ít nhất sáu đoạn tự viết hoặc được phép sử dụng, so mốc câu đầu và ViT5, báo ROUGE-L, độ dài và số lỗi tên, phủ định hoặc số. Chốt mỗi tham chiếu trước khi xem mô hình dự đoán.

```python
evaluation = []
# TODO: Chuẩn bị nguồn, tham chiếu và bảng lỗi cho cả hai hệ.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| chrF dựa trên gì? | N-gram ký tự. |
| ROUGE-L dùng loại dãy nào? | Dãy con chung giữ thứ tự. |
| Giới hạn đầu ra đặt ở đâu? | max_new_tokens. |
| Mốc tóm tắt ở bài là gì? | Câu đầu văn bản. |
| Điểm trùng cao đã đủ để dùng đầu ra chưa? | Cần kiểm tra số, tên và phủ định theo nguồn. |

## 🚀 Sang bài tiếp theo

[Project NLP-2](bai_nlp3.08_project_doi_chung_transformer_tieng_viet.md) yêu cầu chọn tác vụ, mốc và dữ liệu đánh giá. Bạn sẽ dùng thước đo nào nếu bản tóm tắt giữ được ý nhưng đổi số?

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** B là đầu ra dịch. A, C và D là đầu ra tác vụ khác.
2. **C.** chrF đếm n-gram ký tự. A, B và D không dùng để tính điểm này.
3. **A.** A giữ thứ tự của đơn vị chung. B, C và D thuộc mã hóa.
4. **D.** D cấp ngân sách đầu ra. A, B và C thuộc đầu vào.
5. **B.** Sai số có thể quan trọng dù nhiều từ trùng. A, C, D chưa kiểm tra nội dung.
6. **A.** Precision và recall cùng 2/3. B, C, D dùng sai độ dài.
7. **C.** C giữ căn chỉnh mẫu. A, B, D không đúng dạng mà hàm corpus nhận.
8. **D.** Từ phủ định thay đổi mệnh đề. A, B, C không mô tả sai lệch.
9. **A.** chrF và ROUGE đo phần chồng lấp chuỗi. B, C, D không liên quan trực tiếp.
10. **C.** C đo điều thước chồng lấp khó bao quát. A, B, D không xử lý sai tên.

### Lời giải thực hành

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

char_metric = CHRF(char_order=1, beta=2)
print(round(char_metric.sentence_score("ab", ["abc"]).score, 2))
print(round(mean_rouge(["mở lúc 9"], ["mở lúc 8"]), 3))

parallel_file = hf_hub_download(
    "Helsinki-NLP/opus-100", "en-vi/validation-00000-of-00001.parquet",
    repo_type="dataset", revision="805090dc28bf78897da9641cdf08b61287580df9",
)
pairs = load_dataset("parquet", data_files=parallel_file, split="train[:8]")
sources = [">>vie<< " + row["translation"]["en"] for row in pairs]
references = [row["translation"]["vi"] for row in pairs]
predictions = generate_texts(sources, mt_tok, mt_model)
print("chrF OPUS-100:", round(CHRF().corpus_score(
    predictions, [references]
).score, 2))

def compare_summaries(sentence_lists, references, limit):
    docs = [" ".join(row) for row in sentence_lists]
    first = [row[0] for row in sentence_lists]
    generated = generate_texts(docs, sum_tok, sum_model, new_tokens=limit)
    return mean_rouge(references, first), mean_rouge(references, generated)
```

Bài 1 cho 71,43 trên thang 0–100 và 0,667 trên thang 0–1. Bài 2 đưa tám câu vào cùng lô rồi chấm theo thứ tự gốc. Lần chạy mẫu đạt chrF 40,42. Ở Bài 3, chạy `compare_summaries` với danh sách câu theo văn bản và tham chiếu cùng thứ tự. Với mỗi hệ, chấm một bảng lỗi gồm ID, chi tiết nguồn, đầu ra và loại lỗi. Báo số lỗi cùng tổng số ca kiểm tra.
