# Bài NLP3.1 – Hugging Face và suy luận theo lô

Bài học kéo dài **2 buổi**. Buổi 1 nạp dữ liệu và kiểm tra đầu vào. Buổi 2 chạy mô hình, so sánh cách chia lô và khảo sát lỗi do cắt văn bản.

## 🎯 Mục tiêu bài học

Sau bài này bạn có thể…

- Nạp một tập dữ liệu, tokenizer và checkpoint đúng phiên bản từ Hugging Face.
- Đọc kích thước (shape) của `input_ids`, `attention_mask` và `logits` khi chạy nhiều câu.
- Đối chiếu nhãn mô hình với nhãn dữ liệu và kiểm tra kết quả khi đổi kích thước lô.
- Phát hiện câu bị cắt và tra điều kiện sử dụng của mô hình lẫn dữ liệu.

## 🔗 Ôn nhanh kiến thức cần có

- [NLP2.4 – Token con](../giai_doan_nlp2/bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) giải thích vì sao một từ có thể thành nhiều token.
- [NLP2.5 – Self-attention, vị trí và mặt nạ](../giai_doan_nlp2/bai_nlp2.05_self_attention_vi_tri_mat_na.md) nhắc cách đánh dấu vị trí đệm.
- [Bài 3.9 – Vòng lặp huấn luyện PyTorch](../giai_doan_3/bai_3.09_pytorch_training_loop.md) ôn chế độ đánh giá và cách tắt tính gradient.
- [NLP1.8 – Phân loại cảm xúc phản hồi](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md) giới thiệu dữ liệu UIT-VSFC.

## 🧩 Một phản hồi dài vừa tới

Phòng đào tạo có hai phản hồi. Một bạn viết “Dễ hiểu!”. Bạn khác khen tài liệu suốt một đoạn rồi kết thúc bằng “nhưng bài tập thiếu hướng dẫn”. Bạn muốn đưa cả hai câu vào mô hình trong một lượt. Hãy đoán trước khi chạy. Máy ghép hai câu dài ngắn khác nhau bằng cách nào? Nếu phần cuối câu thứ hai bị cắt, mô hình còn thấy lời phàn nàn ở đâu?

## 💡 Trực giác

Hãy hình dung mỗi phản hồi nằm trên một hàng ô. Để xếp các hàng thành hình chữ nhật, bạn chèn ô trống vào cuối hàng ngắn và đánh dấu các ô vừa chèn. Phản hồi quá dài lại giống một câu vượt quá số ô của biểu mẫu. Người đọc chỉ dựa vào phần còn lại để quyết định. Câu ngắn được đệm vẫn giữ nguyên nội dung. Câu bị cắt có thể đổi nghĩa.

## 📖 Từ văn bản đến nhãn

### Ba thành phần cần nạp

**Hugging Face Hub (kho tài nguyên Hugging Face)** lưu và quản lý phiên bản các bộ dữ liệu và mô hình. Trong bài, một kho chứa mô hình phân loại cảm xúc ViSoBERT, còn kho khác chứa phản hồi có nhãn UIT-VSFC. Thư viện `datasets` đọc tệp dữ liệu, `transformers` nạp bộ mã hóa và mô hình, còn PyTorch chạy phép tính.

### 📌 Thuật ngữ

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích và ví dụ |
|---|---|---|
| Dataset | Tập dữ liệu | Tập bản ghi, chẳng hạn mỗi dòng UIT-VSFC có một câu và nhãn cảm xúc. |
| Tokenizer | Bộ mã hóa token | Đổi văn bản thành dãy mã số. Hai tokenizer có thể mã hóa cùng câu bằng những dãy khác nhau. |
| Checkpoint | Bản lưu mô hình | Trọng số ở một thời điểm cùng cấu hình để nạp lại. Bản lưu trong bài đã học phân loại ba cảm xúc. |
| Revision | Phiên bản của kho | Mốc để lấy đúng tệp. Ghim mã commit giúp lần chạy sau dùng cùng bộ tệp. |
| Inference | Suy luận | Dùng trọng số đã có để dự đoán, ví dụ gán nhãn cho “Giảng viên giải thích dễ hiểu”. |
| Batch | Lô | Nhóm mẫu xử lý cùng lượt, ví dụ bốn phản hồi thành bốn hàng trong một tensor. |
| Logit | Điểm thô của lớp | Điểm trước softmax. Lớp có logit lớn nhất của câu cũng có điểm softmax lớn nhất. |

### Tự xếp một lô hai hàng

**Padding (đệm)** thêm token đặc biệt vào hàng ngắn. **Attention mask (mặt nạ chú ý)** đánh dấu token được giữ bằng `1` và phần đệm bằng `0`. **Truncation (cắt ngắn)** bỏ bớt token để vừa giới hạn. Ví dụ, với giới hạn bốn token, tokenizer giữ chỗ cho token đầu và cuối rồi cắt nội dung vượt hai vị trí còn lại.

```text
Câu A trước khi đệm: [0, 11,  2]
Câu B trước khi đệm: [0, 21, 22,  2]

input_ids:           [0, 11,  2,  1]   attention_mask: [1, 1, 1, 0]
                     [0, 21, 22,  2]                   [1, 1, 1, 1]
```

Sơ đồ dùng ID minh họa. `0` và `2` là token đầu và cuối, còn `1` là ID token đệm. Token đầu có ID `0` và mặt nạ bằng `1`. Shape `(2, 4)` nghĩa là hai câu và bốn vị trí mỗi câu. Một trong tám vị trí là phần đệm, tương đương `1 / 8 = 12,5%`.

Trong bài, tokenizer đệm bên phải đến hàng dài nhất **trong lô** sau khi cắt theo `max_length`. Giới hạn tính bằng **token**, gồm cả token đặc biệt. Tokenizer khai báo tối đa 256 token. Ta thử ngân sách nhỏ hơn để quan sát phần văn bản bị mất. [Tài liệu padding và truncation](https://huggingface.co/docs/transformers/main/pad_truncation) · [Cấu hình tokenizer](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/blob/a26dbaacad2a052fc11de1abb63c04dde6783c51/tokenizer_config.json)

### Mỗi câu trả về một hàng điểm

Mô hình trả `logits` có shape `(số câu, 3)`. Dùng **softmax (chuẩn hóa điểm theo lớp)** để đưa mỗi hàng về tổng bằng 1. Softmax lấy hàm mũ của từng logit rồi chia cho tổng các giá trị vừa tính trong hàng đó. Dùng **argmax (chỉ số phần tử lớn nhất)** theo hàng để chọn lớp. Ví dụ, với logit `[0, ln(2), 0]`, trong đó `ln` là logarit tự nhiên, hàm mũ cho trọng số `[1, 2, 1]`. Chia từng trọng số cho tổng `4`, ta được `[0.25, 0.50, 0.25]`. Các điểm không có đơn vị. Lớp thắng có chỉ số `1`, ứng với `POS`. Muốn biết trong số dự đoán đạt điểm 0,90 có bao nhiêu dự đoán đúng, cần đối chiếu với nhãn thật.

| Ý nghĩa | ID trong UIT-VSFC | ID của mô hình |
|---|---:|---:|
| Tiêu cực | 0 | 0 (`NEG`) |
| Trung tính | 1 | 2 (`NEU`) |
| Tích cực | 2 | 1 (`POS`) |

Đối chiếu theo tên nhãn. Ví dụ, mô hình trả ID `1` còn dữ liệu ghi ID `2` thì cả hai đều chỉ lớp tích cực. [Thẻ dữ liệu UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) · [Cấu hình mô hình](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/blob/a26dbaacad2a052fc11de1abb63c04dde6783c51/config.json)

### Đọc thẻ mô hình và thẻ dữ liệu

**Model card (thẻ mô hình)** mô tả tác vụ, dữ liệu đã dùng và cách nạp. Ví dụ, thẻ ViSoBERT liệt kê UIT-VSFC trong các nguồn dùng khi xây dựng checkpoint. Bài này dùng UIT-VSFC để tập đọc đầu ra và đối chiếu nhãn. Muốn đo khả năng tổng quát hóa, cần dữ liệu giữ riêng và kiểm tra trùng với dữ liệu phát triển mô hình. [Thẻ mô hình ở phiên bản dùng trong bài](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/blob/a26dbaacad2a052fc11de1abb63c04dde6783c51/README.md)

**Dataset card (thẻ dữ liệu)** mô tả các cột, nhãn, tập chia và điều kiện sử dụng. Ví dụ, UIT-VSFC ghi giấy phép là `unknown`. Thẻ checkpoint được ghim cũng thiếu trường giấy phép. Khi dự định phát hành lại dữ liệu hoặc dùng checkpoint trong sản phẩm, ghi rõ điều khoản còn thiếu và xác minh với bên công bố. [Thông tin giấy phép UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback#licensing-information) · [Thẻ checkpoint](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert/blob/a26dbaacad2a052fc11de1abb63c04dde6783c51/README.md)

## 💻 Thực hành trên Colab

Chạy theo thứ tự trong phiên Colab mới. CPU đủ cho số câu trong bài. Lần đầu cần mạng để tải tệp dữ liệu và khoảng 390 MB trọng số. Mã chọn các dòng cố định và không lấy mẫu ngẫu nhiên. Điểm có thể chênh nhẹ giữa thiết bị và phiên bản PyTorch.

### Ô 0 – Cài thư viện

Dùng PyTorch có sẵn trên Colab. Kết quả dự kiến là hai gói cài thành công.

```python
%pip install -q "transformers==4.57.6" "datasets==4.5.0"
```

### Ô 1 – Nạp tập validation

Sau Ô 0, tải tệp Parquet ở phiên bản đã ghim. In số dòng, tên cột và tên các lớp cảm xúc.

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

DATA_ID = "uitnlp/vietnamese_students_feedback"
DATA_REV = "2d76906157232f87e9883fa37ebfc91ffdee1f83"
validation_file = hf_hub_download(
    DATA_ID, "default/validation/0000.parquet",
    repo_type="dataset", revision=DATA_REV,
)
# Đọc đúng tập validation từ nguồn công bố.
validation = load_dataset(
    "parquet", data_files={"validation": validation_file}, split="validation"
)
sentiment = validation.features["sentiment"]
print(len(validation), validation.column_names)
print(sentiment.names)
```

```text
1583 ['sentence', 'sentiment', 'topic']
['negative', 'neutral', 'positive']
```

### Ô 2 – Nạp tokenizer và checkpoint

Sau Ô 0, dùng cùng kho và commit cho cả hai. Kết quả cho biết giới hạn tokenizer, ánh xạ nhãn và môi trường đang chạy.

```python
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "5CD-AI/Vietnamese-Sentiment-visobert"
MODEL_REV = "a26dbaacad2a052fc11de1abb63c04dde6783c51"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, revision=MODEL_REV, use_safetensors=True
).to(device)
# Chế độ đánh giá tắt dropout.
model.eval()
print(tokenizer.model_max_length, model.config.id2label)
print(device, torch.__version__, transformers.__version__)
```

Dòng giới hạn và nhãn dự kiến.

```text
256 {0: 'NEG', 1: 'POS', 2: 'NEU'}
```

### Ô 3 – Nhìn phần đệm và phần cắt

Sau Ô 2, dùng hai câu tự tạo. Câu ngắn cho thấy vùng đệm. Cặp giới hạn 16 và 128 giúp đối chiếu phần cuối câu dài ở bài tập.

```python
examples = [
    "Dễ hiểu!",
    "Tài liệu đầy đủ. " * 12 + "Nhưng bài tập thiếu hướng dẫn.",
]

def encode(texts, max_length):
    # Tokenizer thêm token đặc biệt, cắt rồi đệm trong lô.
    return tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors="pt",
    )

budget = 16
encoded = encode(examples, budget)
full_ids = tokenizer(examples, truncation=False)["input_ids"]
kept = encoded["attention_mask"].sum(dim=1).tolist()
print("Shape:", tuple(encoded["input_ids"].shape))
print("Bị cắt:", [len(ids) > budget for ids in full_ids])
print("Có đệm ở câu ngắn:", kept[0] < budget)
for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"]):
    # Dùng mặt nạ lấy phần mô hình đọc được.
    print(tokenizer.decode(ids[mask.bool()], skip_special_tokens=True))
```

Hai dòng cuối cho thấy câu ngắn còn nguyên và câu dài chỉ giữ phần mở đầu.

```text
Shape: (2, 16)
Bị cắt: [False, True]
Có đệm ở câu ngắn: True
Dễ hiểu!
Tài liệu đầy đủ. Tài liệu đầy đủ. Tài liệu đầy đủ
```

### Ô 4 – Chạy suy luận và đọc nhãn

Sau Ô 2 và Ô 3, dùng 128 token cho hai câu tự tạo. Hàm dưới đây nhận danh sách câu có ít nhất một phần tử và kích thước lô dương. Các lô được nối theo thứ tự ban đầu. `torch.inference_mode()` tắt tính toán phục vụ gradient trong hàm.

```python
@torch.inference_mode()
def predict_probabilities(texts, batch_size, max_length):
    results = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = encode(batch, max_length).to(device)
        # Mỗi hàng ứng với một câu. Softmax theo chiều lớp.
        logits = model(**inputs).logits
        results.append(logits.softmax(dim=-1).cpu())
    return torch.cat(results, dim=0)

label_names = {"NEG": "negative", "POS": "positive", "NEU": "neutral"}

def predicted_names(probabilities):
    ids = probabilities.argmax(dim=-1).tolist()
    return [label_names[model.config.id2label[i]] for i in ids]

probs = predict_probabilities(examples, batch_size=2, max_length=128)
print("Shape điểm:", tuple(probs.shape))
print("Tổng mỗi hàng gần 1:", torch.allclose(probs.sum(1), torch.ones(2)))
for label, row in zip(predicted_names(probs), probs):
    print(label, round(row.max().item(), 3))
```

Kết quả mẫu trên CPU với PyTorch 2.6.0.

```text
Shape điểm: (2, 3)
Tổng mỗi hàng gần 1: True
positive 0.998
positive 0.992
```

Hai dòng cuối cho biết nhãn và điểm cao nhất của từng câu. Câu dài có 69 token nên toàn bộ nội dung nằm trong giới hạn 128. Dù đã thấy lời phàn nàn, mô hình vẫn gán nhãn tích cực. Hãy đọc lại câu và cân nhắc cách gán nhãn khi một phản hồi vừa khen vừa chê.

### Ô 5 – Đối chiếu từng câu và cả lô trên dữ liệu thật

Sau Ô 1 và Ô 4, chọn sáu dòng validation đầu tiên. Với lô bốn, lượt đầu xử lý bốn câu và lượt cuối xử lý hai câu.

```python
rows = validation[:6]
texts = rows["sentence"]
gold = [sentiment.int2str(i) for i in rows["sentiment"]]
single = predict_probabilities(texts, batch_size=1, max_length=128)
batched = predict_probabilities(texts, batch_size=4, max_length=128)
predicted = predicted_names(batched)
print("Shape:", tuple(batched.shape))
print("Nhãn trùng với chạy từng câu:", predicted == predicted_names(single))
print("Sai khác điểm lớn nhất:", (single - batched).abs().max().item())
for index, (true_name, pred_name) in enumerate(zip(gold, predicted)):
    print(index, true_name, "→", pred_name)
```

```text
Shape: (6, 3)
Nhãn trùng với chạy từng câu: True
Sai khác điểm lớn nhất: 5.587935447692871e-09
0 negative → negative
1 negative → negative
2 positive → positive
3 negative → negative
4 negative → negative
5 negative → negative
```

Hai cách chạy dự kiến cho cùng nhãn với sai khác số thực nhỏ. Nếu nhãn đổi, kiểm tra thứ tự, token được giữ, mặt nạ và xem hai điểm cao nhất có quá sát nhau hay không. Sáu dòng cuối đối chiếu với nhãn dữ liệu, để bạn phân biệt lỗi phân loại với khác biệt giữa hai cách chạy.

## ⚠️ Lỗi thường gặp

| Dấu hiệu | Cách kiểm tra và sửa |
|---|---|
| Ghép câu thành tensor báo lỗi chiều dài | In chiều dài từng dãy. Bật `padding=True` và truyền cả `attention_mask`. |
| Câu rất dài bị lỗi hoặc mất lời phàn nàn cuối | Đếm token trước cắt, gồm token đặc biệt. Giải mã phần giữ lại và thử ngân sách phù hợp. |
| Nhãn trung tính và tích cực bị đảo khi chấm | Đọc `id2label` và `int2str`, rồi quy về cùng tên. |
| Kết quả khó lặp lại | Ghim commit của tokenizer và checkpoint. Gọi `model.eval()`, ghi thiết bị và phiên bản thư viện. |
| Câu không dấu, có phủ định hoặc emoji dễ bị gán sai | Thử từng cặp tự tạo, chẳng hạn “dễ hiểu” và “không dễ hiểu”. Ghi nhãn kỳ vọng trước khi chạy. |

## 🌍 Ứng dụng thực tế

- **Giáo dục.** Gắn nhãn phản hồi theo lô rồi đọc kỹ các câu có cả khen lẫn chê.
- **Thương mại điện tử.** Gom đánh giá gần bằng nhau về độ dài để giảm đệm. Đo thời gian xử lý cùng số mẫu trước khi chọn kích thước lô.
- **Hỗ trợ phần mềm.** Sàng lọc phản hồi chưa hài lòng để nhân viên đọc trước. Thử nhóm tiếng Việt lẫn tên tính năng tiếng Anh vì các cụm này có thể sinh nhiều token con.

## 📝 Tóm tắt

- Nạp tokenizer và checkpoint cùng phiên bản. Ghi phiên bản dữ liệu riêng.
- Đệm để ghép tensor, truyền mặt nạ và đếm token trước cắt để phát hiện nội dung bị mất.
- Đọc điểm theo hàng và so nhãn bằng tên. Đối chiếu chạy lô với chạy từng câu trên cùng đầu vào.
- Tra thẻ mô hình và thẻ dữ liệu để xác định nguồn và điều kiện sử dụng.

```text
Dữ liệu → các câu theo lô → tokenizer → input_ids + attention_mask
                                              ↓
Tên nhãn ← id2label ← argmax theo hàng ← logits của checkpoint
```

## ✅ Trắc nghiệm

### Nhớ và hiểu

1. Thành phần nào tạo `input_ids` từ văn bản?  
   A. Tokenizer · B. Mô hình phân loại · C. Softmax · D. Thẻ dữ liệu
2. Vị trí đệm có giá trị nào trong `attention_mask` của bài?  
   A. ID token đệm · B. 1 · C. 0 · D. Logit thấp nhất
3. `model.eval()` có tác dụng gì với dropout?  
   A. Đặt lại trọng số · B. Tắt dropout ở chế độ đánh giá · C. Đổi nhãn · D. Cắt văn bản
4. Thông tin nào giúp lấy lại đúng bản trọng số đã dùng?  
   A. Số câu trong lô · B. Tên thiết bị · C. Điểm lớn nhất · D. Mã kho và commit

### Vận dụng

5. Ba câu có 4, 7 và 5 token, đã gồm token đặc biệt. Đệm đến câu dài nhất và giữ nguyên nội dung. Shape là gì?  
   A. `(7, 3)` · B. `(3, 7)` · C. `(3, 16)` · D. `(1, 7)`
6. `logits.shape` là `(4, 3)`. Muốn chọn một lớp cho mỗi câu, dùng gì?  
   A. `logits.argmax(dim=0)` · B. `logits.argmax()` · C. `logits.argmax(dim=-1)` · D. `logits.sum(dim=-1)`
7. Một câu có 130 token gồm cả token đặc biệt. Giới hạn cắt là 128. Điều gì xảy ra?  
   A. Câu bị cắt, cần xem phần giữ lại · B. Cần đệm hai token · C. Còn nguyên nếu chạy CPU · D. Chỉ bị cắt khi chạy chung lô
8. Mô hình trả ID `1` và dữ liệu ghi ID `2`. Theo bảng nhãn của bài, hai bên có đồng ý?  
   A. Không, số khác nhau · B. Không, cả hai là nhãn trung tính · C. Cần tính softmax lại · D. Có, cả hai là tích cực

### Phân tích

9. Muốn xác định vì sao một câu dài đổi nhãn khi cho vào lô. Nên kiểm tra gì trước?  
   A. Đổi mô hình ngay · B. Giữ cùng giới hạn cắt và so token được giữ cùng mặt nạ · C. Bỏ mặt nạ · D. So ID dự đoán với ID token cuối
10. Thẻ mô hình liệt kê UIT-VSFC trong dữ liệu phát triển. Sáu dự đoán trên UIT-VSFC đều đúng. Kết luận nào có cơ sở?  
    A. Mô hình đạt điểm tuyệt đối ở mọi trường · B. UIT-VSFC chắc chắn độc lập · C. Sáu dòng giúp kiểm tra quy trình, cần tập độc lập để đo tổng quát hóa · D. Checkpoint mặc nhiên dùng được trong sản phẩm

## 🛠️ Thực hành

### Bài 1 – Quan sát phần cuối câu

Sau Ô 4, mã hóa `examples` với giới hạn 16 và 128. In phần mô hình đọc được và nhãn dự đoán của câu dài. Trước hết, lấy mask hàng thứ hai. Sau đó dùng mask lọc `input_ids` rồi gọi `decode`. Cuối cùng, chạy suy luận với cùng giới hạn và xem nhãn có đổi không.

```python
for budget in (16, 128):
    batch = encode(examples, budget)
    # TODO: Lọc vị trí đệm rồi giải mã hàng thứ hai.
    # TODO: Chạy dự đoán ở cùng giới hạn và in nhãn của câu dài.
```

### Bài 2 – Đọc lỗi trên 32 dòng dữ liệu thật

Sau Ô 5, lấy 32 dòng validation đầu của [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback). Với lô tám, đếm câu bị cắt ở 32 token rồi tìm dòng dự đoán khác nhãn nguồn. Gợi ý dùng `sentiment.int2str` và giữ chỉ số dòng khi đối chiếu.

```python
subset = validation[:32]
budget = 32
# TODO: Đếm token trước cắt cho từng dòng.
# TODO: Suy luận theo lô tám và đối chiếu tên nhãn.
```

### Bài 3 – Kiểm tra phủ định, dấu và emoji

Tự viết ba cặp câu và ghi nhãn kỳ vọng trước khi chạy. Nộp bảng gồm câu, nhóm biến đổi, nhãn kỳ vọng, nhãn dự đoán, điểm cao nhất và số token trước khi cắt. Mỗi cặp chỉ thay đổi một yếu tố. Báo ít nhất một nhận xét về phần văn bản mô hình giữ lại và giới hạn của kết luận từ sáu câu.

```python
pairs = {}  # TODO: Điền ba cặp và nhãn kỳ vọng.
# TODO: Viết mã tạo bảng theo yêu cầu.
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vì sao cần đúng tokenizer của checkpoint? | ID token phải có đúng nghĩa mà mô hình đã học. |
| Đệm và cắt làm gì với câu? | Đệm thêm vị trí trống. Cắt có thể bỏ nội dung. |
| ID token và mặt nạ có vai trò gì? | ID định danh token. Mặt nạ đánh dấu vị trí được giữ. |
| Vì sao so nhãn theo tên? | Mô hình và dữ liệu có thể đánh số lớp khác nhau. |
| Chạy suy luận theo lô tác động thế nào đến trọng số? | Trọng số giữ nguyên. |

## 🚀 Chuẩn bị cho bài sau

Ở NLP3.2, bạn sẽ tinh chỉnh mô hình và so macro-F1 cùng độ trễ với mốc TF-IDF. Nếu mô hình đoán sai nhiều câu trung tính, bạn sẽ dùng tập nào để thử cách sửa và giữ tập nào để đo kết quả cuối? [NLP3.2 – Fine-tuning cho phân loại văn bản](bai_nlp3.02_fine_tuning_phan_loai_van_ban.md)

## 🔒 Đáp án

### Trắc nghiệm

1. **A.** Tokenizer tạo dãy ID. B nhận đầu vào đã mã hóa, C đổi điểm thành phân bố và D mô tả dữ liệu.
2. **C.** Mặt nạ dùng 0 cho phần đệm. A nằm trong `input_ids`, B đánh dấu token được giữ và D thuộc đầu ra.
3. **B.** Chế độ đánh giá tắt dropout. A liên quan khởi tạo trọng số, C thuộc ánh xạ nhãn và D thuộc tokenizer.
4. **D.** Mã kho xác định nguồn, commit xác định phiên bản. A, B và C là thông tin của lần chạy.
5. **B.** Có ba hàng dài bảy token. A đảo chiều, C lấy tổng độ dài và D chỉ có một hàng.
6. **C.** Chiều cuối chứa ba lớp. A chọn câu theo từng lớp, B lấy một chỉ số cho cả tensor và D cộng điểm.
7. **A.** 130 vượt 128. B thêm vào câu đã dài, C nhầm giới hạn với thiết bị và D nhầm giới hạn với cách chia lô.
8. **D.** Cả hai ID quy về `positive`. A so sai hệ mã, B chọn sai lớp và C không giải quyết ánh xạ.
9. **B.** So đầu vào trước khi xét sai số tính toán. A đổi biến cần kiểm tra, C bỏ thông tin về đệm và D trộn hai hệ ID.
10. **C.** Sáu dòng hỗ trợ kiểm thử. A suy rộng vượt dữ liệu, B thiếu căn cứ về nguồn và D cần điều khoản riêng.

### Lời giải bài 1

```python
for budget in (16, 128):
    batch = encode(examples, budget)
    visible = batch["input_ids"][1, batch["attention_mask"][1].bool()]
    text = tokenizer.decode(visible, skip_special_tokens=True)
    scores = predict_probabilities(examples, 2, budget)
    print(budget, text, predicted_names(scores)[1])
```

Ở 16 token, phần giữ lại nằm ở đầu câu. Ở 128 token, kiểm tra lời “thiếu hướng dẫn” có mặt. Đọc phần giải mã để kết luận về nội dung bị mất, kể cả khi nhãn giữ nguyên.

### Lời giải bài 2

```python
subset = validation[:32]
budget = 32
lengths = [
    len(ids)
    for ids in tokenizer(subset["sentence"], truncation=False)["input_ids"]
]
names = predicted_names(predict_probabilities(subset["sentence"], 8, budget))
print("Số câu bị cắt:", sum(length > budget for length in lengths))
for i, (label_id, name) in enumerate(zip(subset["sentiment"], names)):
    true_name = sentiment.int2str(label_id)
    if true_name != name:
        print(i, true_name, name, "bị cắt:", lengths[i] > budget)
```

Lần chạy mẫu có 4 câu bị cắt. Hai dự đoán khác nhãn nguồn ở chỉ số 18 và 30, đều là câu trung tính được dự đoán thành tiêu cực. Cả hai câu đều nằm trong giới hạn 32 token. Dùng chỉ số để đọc lại chúng và xem từ ngữ nào có thể khiến mô hình chọn nhãn tiêu cực.

### Lời giải tham khảo bài 3

```python
pairs = {
    "phủ định": [("Bài dễ hiểu.", "positive"),
                 ("Bài không dễ hiểu.", "negative")],
    "bỏ dấu": [("Thầy giảng dễ hiểu.", "positive"),
               ("Thay giang de hieu.", "positive")],
    "emoji": [("Bài khó hiểu.", "negative"),
              ("Bài khó hiểu. 😞", "negative")],
}
for group, pair in pairs.items():
    texts = [text for text, _ in pair]
    lengths = [
        len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]
    ]
    scores = predict_probabilities(texts, 2, 128)
    for item, name, row, length in zip(
        pair, predicted_names(scores), scores, lengths
    ):
        text, expected = item
        print(group, text, expected, name, round(row.max().item(), 3), length)
```

Nếu cả sáu độ dài đều dưới 128, văn bản được giữ nguyên về độ dài token trong phép thử. Một nhãn đổi khi bỏ dấu là trường hợp cần đọc thêm. Sáu câu tự soạn chưa đủ để đo tỷ lệ lỗi trên toàn bộ phản hồi không dấu.
