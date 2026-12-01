# Bài NLP2.3 – RNN, LSTM và cầu nối Seq2Seq

> **NLP2 · 2 buổi.** Buổi 1 theo dõi trạng thái ẩn. Buổi 2 huấn luyện một bộ đảo chuỗi nhỏ.

## 🎯 Sau bài này bạn có thể

- Theo dõi một lần cập nhật của RNN và đọc trục batch, thời gian, đặc trưng.
- Giải thích vai trò của trạng thái ẩn và trạng thái ô trong LSTM.
- Nối encoder với decoder và dịch đúng đầu vào, nhãn huấn luyện.
- Xác định chỗ thông tin có thể suy giảm khi chuỗi dài.

## 🔗 Ôn nhanh

Bài 3.8–3.9 ôn PyTorch và vòng lặp huấn luyện. Bài 3.11–3.12 giới thiệu mô hình chuỗi và attention. NLP2.2 tra vector theo token.

## 🧩 Truyền câu qua một ghi chú

Một người đọc “Cơ sở vật chất khá ổn, nhưng cuối buổi mạng thường xuyên mất”. Họ chỉ được gửi một ghi chú ngắn cho người viết tóm tắt. Nếu ghi chú quên từ “mạng”, chuyện gì xảy ra? Hãy thử lại với một câu dài gấp đôi.

## 💡 Trực giác

RNN cập nhật ghi chú sau mỗi token. LSTM có thêm một ô lưu và các nút điều chỉnh lượng thông tin giữ, ghi và đưa ra. Seq2Seq dùng người thứ nhất đọc nguồn và người thứ hai viết đích. Nếu chỉ chuyển ghi chú cuối, mọi thông tin nguồn đều phải đi qua nó.

## 📖 Trạng thái, cổng và hai chuỗi

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Recurrent Neural Network (RNN) | Mạng nơ-ron hồi quy | Dùng chung luật cập nhật trạng thái qua các bước. | Đọc “chưa” rồi dùng trạng thái đó khi đọc “tốt”. |
| Hidden state | Trạng thái ẩn | Vector mang thông tin từ các bước đã đọc. | `h[:, -1]` chọn trạng thái bước cuối trong output dạng batch trước. |
| Long Short-Term Memory (LSTM) | Bộ nhớ dài ngắn hạn | Duy trì trạng thái ẩn và trạng thái ô, cập nhật bằng cổng. | Giữ tín hiệu liên quan đến phủ định qua nhiều bước. |
| Sequence-to-sequence (Seq2Seq) | Chuyển chuỗi sang chuỗi | Đọc chuỗi nguồn và tạo một chuỗi đích. | Dịch câu hoặc đảo token trong ví dụ nhỏ. |
| Teacher forcing | Cấp token thật khi huấn luyện | Decoder nhận token đích thật ở bước trước trong huấn luyện. | Đầu vào `BOS 3 2 1`, nhãn `3 2 1 EOS`. |

### Một RNN vô hướng

Cập nhật $h_t=\tanh(w_x x_t+w_h h_{t-1}+b)$. Chỉ số $t$ là bước, $x_t$ là đầu vào tại bước đó, $h_{t-1}$ là trạng thái cũ, $w_x,w_h$ là trọng số và $b$ là hệ số chặn. Các giá trị là số thực không đơn vị. Với $h_0=0$, $w_x=1$, $w_h=0{,}5$, $b=0$, $x_1=1$ và $x_2=0$, ta có $h_1\approx0{,}762$ và $h_2\approx0{,}363$. Ảnh hưởng đầu chuỗi yếu đi trong cấu hình này. Khi học, gradient cũng có thể nhỏ hoặc lớn qua nhiều phép biến đổi liên tiếp. LSTM giúp giữ tín hiệu qua trạng thái ô, với mức giữ phụ thuộc cổng. Ví dụ giữ 80% ô cũ 0,5 và ghi thêm 0,1 cho ô mới $0{,}8\times0{,}5+0{,}1=0{,}5$.

### Cách đọc tensor và đường đi khi sinh

Với `batch_first=True`, đầu vào sau embedding là `[B,T,E]`. `B` đếm chuỗi, `T` đếm bước, `E` đếm chiều embedding. Output của LSTM một hướng có shape `[B,T,H]` với `H` là số chiều trạng thái. Cặp cuối `(h,c)` vẫn có shape `[L,B,H]` cho `L` tầng. Mô hình này dùng một tầng cùng kích thước cho cả encoder và decoder. [Tài liệu LSTM của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)

```text
Nguồn 1 2 3 → encoder → (h, c) → khởi tạo decoder
Train     decoder nhận BOS 3 2 1 → nhãn 3 2 1 EOS
Suy luận  decoder nhận BOS → token đoán → bước tiếp
```

Mô hình Seq2Seq đời đầu dùng trạng thái cố định từ encoder. Khi nguồn dài, nhiều thông tin phải đi qua cùng vector. Attention ở NLP2.5 mở đường để decoder tham chiếu nhiều vị trí nguồn. [Bài báo Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)

## 💻 Thực hành trên Colab

### Ô 1 – Tính hai bước RNN

Chạy trước với dữ liệu tự tạo.

```python
from math import tanh

state = 0.0
for x in (1.0, 0.0):
    # Giữ lại một phần trạng thái cũ.
    state = tanh(x + 0.5 * state)
    print(f"{state:.3f}")
```

```text
0.762
0.363
```

### Ô 2 – Tạo bộ đảo chuỗi

Chạy với PyTorch có sẵn trên Colab. Token 0 mở đích, 4 đóng đích, 1–3 là dữ liệu. Các lớp trả logits trên năm token. Dùng seed 42 và một luồng CPU cho ví dụ nhỏ.

```python
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)

class ReverseSeq2Seq(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 8)
        self.encoder = nn.LSTM(8, 16, batch_first=True)
        self.decoder = nn.LSTM(8, 16, batch_first=True)
        self.output = nn.Linear(16, vocab_size)

    def encode(self, source_ids):
        return self.encoder(self.embedding(source_ids))

    def decode(self, decoder_ids, state):
        sequence, state = self.decoder(self.embedding(decoder_ids), state)
        return self.output(sequence), state

src = torch.tensor([[1, 2, 3], [3, 1, 2], [2, 3, 1]])
reverse = src.flip(1)
decoder_in = torch.cat([torch.zeros_like(src[:, :1]), reverse], dim=1)
target = torch.cat([reverse, torch.full_like(src[:, :1], 4)], dim=1)

model = ReverseSeq2Seq(5)
sequence, (h, c) = model.encode(src)
logits, _ = model.decode(decoder_in, (h, c))
print(tuple(sequence.shape), tuple(h.shape), tuple(c.shape))
print(tuple(logits.shape), tuple(target.shape))
```

```text
(3, 3, 16) (1, 3, 16) (1, 3, 16)
(3, 4, 5) (3, 4)
```

### Ô 3 – Học rồi sinh từng bước

Chạy sau Ô 2. Dùng cross-entropy với mỗi vị trí là một dự đoán. `flatten(0, 1)` gộp trục batch và thời gian, giữ trục từ vựng. Ví dụ kiểm tra mô hình có ghi nhớ ba chuỗi train. Chuỗi ngoài train dùng thăm dò.

```python
def train_model(model, source_ids, decoder_ids, labels, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(steps):
        optimizer.zero_grad()
        _, state = model.encode(source_ids)
        scores, _ = model.decode(decoder_ids, state)
        loss = nn.functional.cross_entropy(
            scores.flatten(0, 1), labels.flatten()
        )
        loss.backward()
        optimizer.step()
    return float(loss.detach())

@torch.inference_mode()
def generate(model, source_ids, max_steps=4):
    _, state = model.encode(source_ids)
    token = torch.zeros_like(source_ids[:, :1])
    result = []
    for _ in range(max_steps):
        scores, state = model.decode(token, state)
        token = scores[:, -1].argmax(dim=-1, keepdim=True)
        value = token.item()
        if value == 4:
            break
        result.append(value)
    return result

loss = train_model(model, src, decoder_in, target, steps=120)
print("Lỗi nhỏ hơn 0.05:", loss < 0.05)
print("Train:", generate(model, src[:1]))
print("Chuỗi mới:", generate(model, torch.tensor([[1, 3, 2]])))
```

```text
Lỗi nhỏ hơn 0.05: True
Train: [3, 2, 1]
Chuỗi mới: [2, 1, 3]
```

`generate` nhận từng chuỗi một vì dùng `item()`. Ở lần chạy mẫu, chuỗi mới `1 3 2` cần cho `[2, 3, 1]` nhưng bị đảo sai hai vị trí cuối. Dự đoán có thể đổi theo phiên bản PyTorch và cách khởi tạo. Muốn kết luận mô hình học quy tắc, cần chấm trên nhiều chuỗi chưa thấy.

## ⚠️ Lỗi thường gặp

- **Truyền nhãn cùng vị trí vào decoder.** Decoder có thể đọc ngay đáp án. Dịch đầu vào một bước và in hàng đầu của hai tensor.
- **Đọc sai trục trạng thái.** `batch_first` áp dụng cho chuỗi output, còn `h` và `c` vẫn bắt đầu bằng trục tầng và hướng.
- **Giữ teacher forcing lúc sinh.** Điểm suy luận lạc quan. Cấp token vừa dự đoán cho bước kế tiếp.
- **Lấy bước pad làm trạng thái cuối.** Với chuỗi độ dài khác nhau, cần dùng độ dài thật hoặc gói chuỗi bằng `pack_padded_sequence`. Ví dụ trên dùng các nguồn cùng độ dài.

## 🌍 Ứng dụng

- Dịch máy chuyển chuỗi câu nguồn sang chuỗi câu đích.
- Nhận dạng chữ viết dùng biểu diễn theo dãy vị trí.
- Hệ thống bảo trì đọc chuỗi sự kiện hoặc mã lỗi theo thời gian.

## 📝 Tóm tắt

RNN chia sẻ luật cập nhật, LSTM giữ thêm trạng thái ô. Seq2Seq đơn giản chuyển trạng thái encoder sang decoder. Khi sinh, decoder tự nhận lại token mình vừa chọn.

```text
Nguồn → embedding → encoder → trạng thái h và c
Đích đã dịch hoặc token vừa chọn → decoder → logits → token
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. RNN chia sẻ gì giữa các bước? A. Nhãn thật · B. Trọng số cập nhật · C. Vị trí nhãn · D. Mọi trạng thái
2. LSTM trả trạng thái nào? A. Chỉ nhãn · B. Chỉ token · C. h và c · D. Chỉ thời gian
3. Teacher forcing cấp gì? A. Token thật ở bước trước · B. Token thật cùng vị trí · C. Token từ test · D. Chỉ BOS mọi bước
4. Trong bài, encoder truyền gì cho decoder? A. Toàn bộ lớp nhãn · B. Seed · C. Chỉ E · D. Cặp trạng thái cuối

**Vận dụng**

5. Batch 3, dài 4, ẩn 16 cho shape output nào? A. (4,3,16) · B. (3,4,16) · C. (3,16,4) · D. (1,3,16)
6. Đích là `2 1 EOS`. Decoder train nhận gì? A. `2 1 EOS` · B. `EOS 2 1` · C. `BOS 2 1` · D. `BOS EOS 2`
7. Sau BOS, decoder đoán 2. Suy luận đưa gì bước sau? A. 2 · B. Token thật chưa biết · C. Vocab · D. EOS luôn
8. Một tầng, batch 3, ẩn 16 có shape h nào? A. (3,16) · B. (3,3,16) · C. (3,16,1) · D. (1,3,16)

**Phân tích**

9. Loss train rất nhỏ nhưng đảo sai chuỗi mới. Điều gì hợp lý? A. Chắc chắn lỗi thư viện · B. Có thể mô hình ghi nhớ train · C. Chỉ cần tăng số chữ số · D. Đã tổng quát hóa
10. Nguồn dài làm bản tóm cố định bỏ sót chi tiết. Cơ chế nào mở thêm đường thông tin? A. Đổi font · B. Đảo tên lớp · C. Attention lên các vị trí nguồn · D. Xóa BOS

## 🛠️ Thực hành


1. **Cơ bản.** Đổi hệ số nhớ ở Ô 1 từ 0,5 sang 0,9. In bước thứ hai, rồi so với 0,363.
2. **Trung bình.** Nạp [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) theo Ô 1 của [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md). Tạo 32 đầu vào từ ba token đầu của câu train đủ dài, đầu ra đảo thứ tự. Gợi ý dùng ID từ 5 trở lên và giữ BOS/EOS là 0/4.
3. **Thử thách.** Kiểm tra quy tắc đảo chuỗi trên độ dài mới. Đạt khi có tập giữ riêng, tỉ lệ đúng cả chuỗi và ví dụ cho thấy vị trí mô hình hay sai.

```python
# TODO 1: Thay hệ số và in trạng thái mới.
# TODO 2: Tạo ids, decoder_in, target từ UIT-VSFC.
# TODO 3: Chốt độ dài train, validation và kiểm tra đúng cả chuỗi.
lengths = {"train": [3], "validation": [3, 4, 6]}
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| RNN truyền gì qua bước? | Trạng thái ẩn. |
| LSTM giữ thêm gì? | Trạng thái ô. |
| `batch_first` đổi trục nào? | Trục batch trong chuỗi đầu vào và đầu ra. |
| Teacher forcing cấp gì? | Token đích thật từ bước trước. |
| Tại sao thử chuỗi mới? | Để phân biệt ghi nhớ và học quy tắc. |

## 🚀 Sang bài sau

Ở đây ta tự gán ID. Khi chuỗi tiếng Việt có từ mới hoặc emoji, dùng cách nào để tạo ID cho mô hình? [NLP2.4](bai_nlp2.04_token_con_bpe_wordpiece_unigram.md) thử hai tokenizer thật.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Cùng luật chạy nhiều lần. A và C thay theo dữ liệu, D thay theo đầu vào.
2. **C.** h là ẩn, c là ô. A và B thuộc đầu ra tác vụ, D là chỉ số.
3. **A.** Dịch đầu vào một bước. B làm lộ đáp án, C sai tập, D bỏ ngữ cảnh.
4. **D.** Cặp h và c khởi tạo decoder. A, B và C thiếu thông tin trạng thái.
5. **B.** Batch đứng đầu. A đổi thứ tự, C chuyển sai trục, D là dạng trạng thái cuối.
6. **C.** Dịch phải và mở bằng BOS. A lộ đích, B mở sai, D giữ sai thứ tự.
7. **A.** Dùng dự đoán vừa có. B chỉ dùng lúc huấn luyện, C là kích thước hay bảng tra, D làm dừng hoặc đổi chuỗi.
8. **D.** Trục tầng đứng trước batch. A thiếu tầng, B là kiểu chuỗi, C đảo trục.
9. **B.** Cần tập giữ riêng. A và C chưa có bằng chứng, D mâu thuẫn với quan sát.
10. **C.** Decoder có thể tham chiếu nhiều trạng thái. A, B và D không cung cấp thông tin nguồn.

### Lời giải thực hành


1. $h_1$ giữ nguyên. $h_2=\tanh(0{,}9\times0{,}762)\approx0{,}595$. Tín hiệu đầu mạnh hơn ở bước thứ hai của ví dụ.
2. Chạy sau Ô 2–3 và sau khi nạp `source`. Hai tensor đích có 4 bước. Loss cho biết mô hình đang khớp train.
3. Sinh tập chuỗi theo độ dài đã định, loại mọi câu có trong train khỏi validation. So tỉ lệ đúng hoàn toàn và histogram vị trí sai. Đếm lỗi dừng sớm và dùng giới hạn sinh ít nhất bằng độ dài đích cộng một.

```python
rows = [text.split() for text in source["train"]["sentence"][:100]]
prefixes = [row[:3] for row in rows if len(row) >= 3][:32]
vocab = {word: i for i, word in enumerate(
    sorted({word for row in prefixes for word in row}), start=5
)}
ids = torch.tensor([[vocab[word] for word in row] for row in prefixes])
reversed_ids = ids.flip(1)
inputs = torch.cat([torch.zeros_like(ids[:, :1]), reversed_ids], dim=1)
targets = torch.cat([reversed_ids, torch.full_like(ids[:, :1], 4)], dim=1)
tiny = ReverseSeq2Seq(len(vocab) + 5)
print(tuple(ids.shape), tuple(targets.shape))
print(f"Loss train: {train_model(tiny, ids, inputs, targets, 200):.3f}")
```
