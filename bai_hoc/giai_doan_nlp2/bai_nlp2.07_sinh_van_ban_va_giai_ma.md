# Bài NLP2.7 – Sinh văn bản và chiến lược giải mã

> **NLP2 · 2 buổi.** Buổi 1 lần theo greedy và beam search. Buổi 2 thử sampling, nhiệt độ và giới hạn sinh.

## 🎯 Sau bài này bạn có thể

- Mô tả vòng lặp sinh từ logits đến token và điều kiện dừng.
- So greedy, beam search và sampling trên đúng cùng đầu vào.
- Tính ảnh hưởng của temperature và xác định tập top-p.
- Báo cáo độ dài, EOS và lỗi của từng cấu hình.

## 🔗 Ôn nhanh

NLP2.1 chấm xác suất chuỗi, NLP2.4 đọc token, NLP2.6 nối mô hình nhân quả với mục tiêu dự đoán tiếp.

## 🧩 Chọn ngã rẽ nào?

Cùng đầu vào “Đánh giá:”, hệ thống gán “bài” xác suất 60% và “slide” 40%. Sau “bài”, dấu kết thúc chỉ có 55%. Sau “slide”, dấu kết thúc có 90%. Câu hoàn chỉnh nào có xác suất lớn hơn? Liệu chọn token đứng đầu tại từng bước sẽ tìm ra câu đó?

## 💡 Trực giác

Greedy rẽ vào lối có điểm cao nhất ngay trước mặt. Beam giữ vài lối để so tiếp. Sampling rút một lối theo tỉ lệ, cho phép kết quả thay đổi. Cả ba phải dừng khi đã kết thúc hoặc dùng hết số bước cho phép.

## 📖 Từ điểm token đến chuỗi

| Thuật ngữ | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Greedy decoding | Giải mã tham lam | Chọn token có điểm cao nhất mỗi bước. | Chọn “bài” ở bước đầu. |
| Beam search | Tìm kiếm theo chùm | Giữ nhiều tiền tố có điểm cao rồi mở rộng chúng. | Beam 2 giữ “bài” và “slide”. |
| Sampling | Lấy mẫu | Rút token theo phân bố xác suất thay vì chọn cố định. | Token xác suất 40% vẫn có thể được chọn. |
| Temperature | Nhiệt độ | Chia logits trước softmax để đổi độ tập trung. | Nhiệt độ thấp làm xác suất tập trung hơn. |
| Top-p hoặc nucleus sampling | Lấy mẫu trong nhóm xác suất tích lũy | Giữ nhóm nhỏ nhất có tổng xác suất đạt p rồi chuẩn hóa lại. | Với 0,60, 0,28, 0,12 và $p=0{,}8$, giữ hai mục đầu. |
| EOS | Token kết thúc chuỗi | Dấu mô hình đã kết thúc. | Dừng khi sinh `</s>`. |

### Tính trên cùng cây

```text
Đánh giá:
  ├─ bài (0,60)   ── EOS (0,55) hoặc hay (0,45)
  └─ slide (0,40) ── EOS (0,90) hoặc rõ (0,10)
```

Điểm chuỗi là tổng log xác suất. Nếu các xác suất bước là $p_i$, điểm $s=\sum_i\ln p_i$ được tính cho token sinh, gồm EOS nếu có. Hai chuỗi nhanh kết thúc có xác suất $0{,}60\times0{,}55=0{,}33$ và $0{,}40\times0{,}90=0{,}36$. Tổng log giữ đúng thứ tự điểm. Greedy chọn “bài”, beam rộng 2 tìm được “slide” trong cây này. Beam có thể bỏ nhánh tối ưu khi chùm nhỏ, và tổng log thường ưu tiên chuỗi ngắn. Khi dùng phạt độ dài, ghi công thức và so trên cùng điều kiện dừng.

### Temperature, top-p và giới hạn

Với logit $z_i$ cho token $i$ và nhiệt độ $T>0$, phân bố là

$$
p_i(T)=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}.
$$

Các logit và nhiệt độ là số không đơn vị. Với hai logit $(\ln3,0)$ và $T=1$, xác suất là $(3/4,1/4)$. Với $T=0{,}5$, tỷ lệ thành $(9/10,1/10)$. Sau temperature, top-p sắp xác suất giảm dần và giữ cả token khiến tổng vượt mốc. Với $(0{,}60,0{,}28,0{,}12)$ và $p=0{,}8$, hai token đầu có tổng $0{,}88$, nên phân bố sau chuẩn hóa là khoảng $(0{,}682,0{,}318,0)$. [Bài báo nucleus sampling](https://arxiv.org/abs/1904.09751)

**Token budget (ngân sách token)** là số bước được cấp. Trong ví dụ, `max_new_tokens` tính riêng số token sinh, kể cả EOS. Khi tới giới hạn mà chưa có EOS, ghi kết quả là bị cắt. Trong ứng dụng thật còn phải kiểm tra giới hạn tổng độ dài của mô hình.

## 💻 Thực hành trên Colab

### Ô 1 – Tạo cùng mô hình và chạy greedy

Cây xác suất tự tạo. Mọi chiến lược dùng chung hàm `next_probs`. Trả cả EOS để nhìn rõ vì sao dừng.

```python
from math import exp, log

prompt = ("Đánh giá:",)
eos = "</s>"
tree = {
    (): {"bài": 0.60, "slide": 0.40},
    ("bài",): {eos: 0.55, "hay": 0.45},
    ("slide",): {eos: 0.90, "rõ": 0.10},
}

def next_probs(prefix):
    return tree.get(prefix[len(prompt):], {eos: 1.0})

def greedy(model, prefix, max_new_tokens):
    generated, score = (), 0.0
    for _ in range(max_new_tokens):
        choices = model(prefix + generated)
        token = max(choices, key=choices.__getitem__)
        generated += (token,)
        score += log(choices[token])
        if token == eos:
            break
    return generated, exp(score)

tokens, prob = greedy(next_probs, prompt, 2)
print(tokens, round(prob, 2))
```

```text
('bài', '</s>') 0.33
```

### Ô 2 – Giữ hai đường bằng beam search

Chạy sau Ô 1. Lưu đường đã kết thúc trong chùm và không mở rộng nó. Ví dụ dùng tổng log, với độ dài sinh tối đa bằng 2.

```python
def beam_search(model, prefix, width, max_new_tokens):
    beam = [((), 0.0)]
    for _ in range(max_new_tokens):
        candidates = []
        for generated, score in beam:
            if generated and generated[-1] == eos:
                candidates.append((generated, score))
                continue
            choices = model(prefix + generated)
            for token, prob in choices.items():
                candidates.append((generated + (token,), score + log(prob)))
        # Khi điểm bằng nhau, giữ thứ tự đã có của ứng viên.
        beam = sorted(candidates, key=lambda item: item[1], reverse=True)
        beam = beam[:width]
        if all(sequence[-1] == eos for sequence, _ in beam):
            break
    return [(sequence, exp(score)) for sequence, score in beam]

for sequence, prob in beam_search(next_probs, prompt, 2, 2):
    print(sequence, round(prob, 2))
```

```text
('slide', '</s>') 0.36
('bài', '</s>') 0.33
```

### Ô 3 – Sampling có seed

Chạy sau Ô 1 với PyTorch có sẵn. Dùng log xác suất gốc như logit tương đương. Cùng seed 42 cho mỗi cấu hình giúp đối chiếu, kết quả rút có thể khác giữa môi trường.

```python
import torch

def nucleus(probs, temperature, top_p):
    logits = torch.tensor([log(p) for p in probs], dtype=torch.float64)
    scaled = (logits / temperature).softmax(dim=0)
    sorted_probs, indices = scaled.sort(descending=True, stable=True)
    # Giữ cả token đầu tiên khiến tổng tích lũy đạt hoặc vượt top_p.
    before = torch.cat([sorted_probs.new_zeros(1), sorted_probs.cumsum(0)[:-1]])
    kept = before < top_p
    final = sorted_probs * kept
    return final / final.sum(), indices

def sample(model, prefix, temperature, top_p, max_new_tokens, seed):
    generator = torch.Generator().manual_seed(seed)
    generated = ()
    for _ in range(max_new_tokens):
        choices = model(prefix + generated)
        probs, indices = nucleus(choices.values(), temperature, top_p)
        pick = torch.multinomial(probs, 1, generator=generator).item()
        token = tuple(choices)[indices[pick].item()]
        generated += (token,)
        if token == eos:
            break
    return generated

for temp, p, budget in [(1.0, 1.0, 2), (0.5, 1.0, 2),
                        (1.0, 0.5, 2), (1.0, 1.0, 1)]:
    distribution, indices = nucleus(next_probs(prompt).values(), temp, p)
    generated = sample(next_probs, prompt, temp, p, budget, seed=42)
    finished = bool(generated) and generated[-1] == eos
    print(temp, p, budget, [round(x, 3) for x in distribution.tolist()],
          generated, "EOS" if finished else "đạt giới hạn")
```

```text
1.0 1.0 2 [0.6, 0.4] ('bài', 'hay') đạt giới hạn
0.5 1.0 2 [0.692, 0.308] ('bài', 'hay') đạt giới hạn
1.0 0.5 2 [1.0, 0.0] ('bài', '</s>') EOS
1.0 1.0 1 [0.6, 0.4] ('bài',) đạt giới hạn
```

Ở bước đầu, `T=0.5` làm phân bố tập trung hơn `T=1.0` dù lần rút mẫu này cho cùng chuỗi. Với `top_p=0.5`, token đầu chiếm 0,6 nên phân bố chuẩn hóa thành `[1.0,0.0]`. Với ngân sách 1, câu ví dụ dừng theo giới hạn vì bước đầu chưa có EOS.

## ⚠️ Lỗi thường gặp

- **Chấm token prompt trong ngân sách sinh.** Các prompt dài nhận ít token đầu ra. Tách độ dài prompt và token sinh.
- **Loại token vượt ngưỡng top-p.** Có thể bỏ hết ở bước đầu. Dựa vào tổng trước token đang xét và chuẩn hóa lại.
- **Dùng score bước cuối thay tổng log.** Bỏ mất chất lượng phần đầu. Cộng điểm từng token sinh.
- **Đọc một lần sampling như kết luận.** Chạy nhiều seed, ghi cấu hình và so trên cùng tập prompt.

## 🌍 Ứng dụng

- Dịch máy thử beam để xếp hạng nhiều phương án ngắn.
- Soạn thảo dùng sampling để tạo nhiều cách diễn đạt.
- Trích một giá trị ngắn có thể dùng greedy với kiểm tra định dạng và giới hạn.

## 📝 Tóm tắt

Greedy chọn ngay, beam giữ nhiều tiền tố, sampling rút theo phân bố. Temperature đổi độ tập trung, top-p lọc khối xác suất. Dừng khi gặp EOS hoặc hết ngân sách.

```text
Tiền tố → mô hình → phân bố token → greedy / beam / sampling
        ← nối token mới ← nếu chưa EOS và còn ngân sách
```

## ✅ Trắc nghiệm

**Nhớ và hiểu**

1. Greedy chọn token nào? A. Điểm thấp nhất · B. Điểm cao nhất hiện tại · C. Luôn EOS · D. Theo seed
2. Beam search giữ gì? A. Một nhãn cảm xúc · B. Một token pad · C. Một tập tiền tố tốt · D. Chỉ chuỗi test
3. Top-p dựa trên gì? A. Tổng xác suất tích lũy · B. Số chữ cái · C. Số tầng · D. Tỉ lệ nhãn của train
4. EOS báo gì? A. Bắt đầu · B. Đệm · C. Hết RAM · D. Kết thúc chuỗi

**Vận dụng**

5. Cây ví dụ cho greedy hoàn chỉnh nào? A. slide EOS · B. bài EOS · C. slide rõ · D. bài hay
6. Hai chuỗi có xác suất 0,33 và 0,36. Tổng log ưu tiên chuỗi nào? A. 0,33 · B. Cả hai · C. 0,36 · D. Tùy đơn vị byte
7. Phân bố 0,60, 0,28, 0,12 với p bằng 0,8 giữ mấy token? A. Hai · B. Một · C. Ba · D. Không
8. Ở cây ví dụ, ngân sách sinh một token dẫn đến gì? A. Luôn EOS · B. Sinh cả câu hai bước · C. Dùng prompt làm EOS · D. Dừng theo giới hạn

**Phân tích**

9. Beam rộng 2 có luôn tìm ra chuỗi tối ưu toàn cục không? A. Có với mọi cây · B. Có thể mất nhánh bị cắt · C. Có nếu chọn một seed · D. Có nếu bỏ EOS
10. Khi so sampling, kiểm soát gì? A. Chỉ chương trình hiển thị · B. Chỉ điểm training · C. Cùng mô hình, prompt và ngân sách, ghi seed · D. Mỗi cấu hình tập khác

## 🛠️ Thực hành


1. **Cơ bản.** Thử beam rộng 1 và 2. In chuỗi đầu bảng của mỗi lượt rồi kiểm tra lại phép nhân xác suất.
2. **Trung bình.** Dùng 500 câu [UIT-VSFC train](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) qua Ô 1 của [NLP1.8](../giai_doan_nlp1/bai_nlp1.08_project_phan_loai_cam_xuc.md). Fit bigram theo Ô 1 của [NLP2.1](bai_nlp2.01_mo_hinh_ngon_ngu_ngram.md), rồi chạy ba chiến lược với cùng tiền tố và ngân sách. Gợi ý trả phân bố cho mọi token đích từ số đếm đã làm trơn.
3. **Thử thách.** Đặt tác vụ sinh nhãn ngắn có định dạng. Đạt khi so nhiều prompt và seed, có tỷ lệ hợp lệ và tách số ca EOS khỏi số ca hết ngân sách.

```python
# TODO 1: So beam width 1 và 2.
# TODO 2: Tạo hàm trả xác suất từ bigram đã fit.
# TODO 3: Ghi nhãn hợp lệ, số token và lý do dừng cho từng lượt.
valid_labels = {"tích cực", "trung tính", "tiêu cực"}
```

## 🃏 Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Greedy giữ mấy đường? | Một đường. |
| Beam cộng gì qua bước? | Log xác suất token sinh. |
| Temperature nhỏ làm gì? | Tập trung phân bố vào logit cao. |
| Top-p giữ token vượt mốc không? | Có, giữ token đầu đưa tổng tới hoặc qua mốc. |
| Khi nào dừng? | EOS hoặc hết ngân sách. |

## 🚀 Sang NLP3

Trong bài này, ta kiểm soát được cả cây xác suất. [NLP3.1 trong lộ trình](../../lo_trinh.md#nlp3) sẽ nạp checkpoint thật, đọc đầu ra theo lô và kiểm tra giới hạn độ dài.

## 🔒 Đáp án

### Trắc nghiệm

1. **B.** Greedy chọn cực đại mỗi bước. A ngược tiêu chí, C và D không phải quy tắc.
2. **C.** Chùm giữ nhiều ứng viên. A, B và D không mô tả trạng thái tìm kiếm.
3. **A.** Sắp và cộng xác suất. B, C và D không phải điều kiện lọc.
4. **D.** EOS là dấu dừng. A dùng BOS, B dùng vai trò pad, C thuộc môi trường.
5. **B.** Greedy chọn 0,60 rồi 0,55. A là phương án beam, C và D chọn nhánh phụ.
6. **C.** Log tăng theo xác suất. A nhỏ hơn, B không hòa, D không liên quan.
7. **A.** Hai token đầu đạt tổng 0,88. B chỉ đạt 0,60, C thừa, D bỏ hết.
8. **D.** Bước đầu chỉ có “bài” và “slide”. A và C gán EOS sai, B vượt ngân sách.
9. **B.** Chùm hữu hạn có thể bỏ tiền tố tốt về sau. A, C và D không khôi phục nhánh.
10. **C.** Kiểm soát đầu vào và chi phí, ghi nguồn ngẫu nhiên. A và B bỏ biến chính, D gây nhiễu.

### Lời giải thực hành


1. Beam 1 theo đường `bài EOS` với 0,33. Beam 2 tìm được `slide EOS` với 0,36.
2. Chạy dưới đây sau các ô chính và sau khi có `source`, `fit_ngram`. Trong mỗi lượt đối chiếu, giữ nguyên tiền tố và ngân sách, chạy sampling với hai seed. Bigram chỉ dùng token ngay trước, nên đầu ra có thể lặp hoặc thiếu nghĩa. Kiểm tra EOS ở phần tử cuối của từng chuỗi.
3. Ví dụ yêu cầu đúng một trong ba nhãn cảm xúc và không thêm giải thích. Dùng tập prompt giữ riêng cùng ngân sách. Báo tỷ lệ đúng định dạng, tỷ lệ đúng nhãn và lỗi bị cắt theo từng cấu hình.

```python
rows = source["train"]["sentence"][:500]
_, vocab, pairs, contexts = fit_ngram(rows, 2)

def real_bigram(prefix):
    token = prefix[-1] if prefix else "<s>"
    if token not in vocab and token != "<s>":
        token = "<unk>"
    total = contexts[token] + len(vocab)
    return {word: (pairs[token, word] + 1) / total for word in sorted(vocab)}

for start in [("giảng", "viên"), ("tài", "liệu", "rất")]:
    print("Tiền tố:", start)
    print("greedy", greedy(real_bigram, start, 5))
    print("beam", beam_search(real_bigram, start, 2, 5)[0])
    for seed in (42, 17):
        print("sampling", seed, sample(real_bigram, start, 0.8, 0.9, 5, seed))
```
