# Lộ trình chi tiết – Giai đoạn 3: Deep Learning nền tảng

> **Tuần 10–14** · 13 bài · 21 buổi học + 1 buổi ôn tập · Project 2: phân loại chữ số viết tay (MNIST)
> Cách dùng: gõ **TẠO BÀI 3.x** (theo mẫu `new_lesson.md`) để nhận nội dung từng bài. Hết giai đoạn, gõ **KẾT THÚC GIAI ĐOẠN 3** (theo mẫu `test.md`).

---

## 1. Giai đoạn này để làm gì?

Ở Giai đoạn 2, bạn **chọn** thuật toán có sẵn rồi gọi `.fit()`. Ở Giai đoạn 3, bạn **tự xây** mô hình: hiểu mạng nơ-ron học thế nào, tự viết vòng lặp huấn luyện, và tự sửa khi mô hình học không tốt.

**Sau giai đoạn này bạn có thể:**
- Giải thích một mạng nơ-ron học như thế nào: forward, loss, backpropagation, cập nhật trọng số. Tính tay được với ví dụ số nhỏ.
- Tự viết một mạng nơ-ron nhỏ chỉ bằng NumPy.
- Viết vòng lặp huấn luyện PyTorch chuẩn: Dataset/DataLoader, train/eval, lưu/tải mô hình, chạy trên GPU.
- Đọc biểu đồ loss để nhận ra overfitting, learning rate sai, mô hình không học. Biết chọn công cụ sửa phù hợp (Dropout, BatchNorm, Early Stopping, đổi optimizer).
- Biết CNN, RNN/LSTM, Transformer giải quyết vấn đề gì, để chọn nhánh CV hay NLP.

---

## 2. Nguyên tắc thiết kế (góc nhìn senior)

1. **Tự xây trước, dùng thư viện sau.** Bài 3.1–3.7 dùng **một mạch xuyên suốt**: một file `mini_nn` bằng NumPy, mỗi bài thêm một mảnh (nơ-ron → lớp → forward → backward → optimizer → mini-batch → regularization). Đến bài 3.8–3.9, bạn viết lại đúng mô hình đó bằng PyTorch, sẽ thấy rõ PyTorch làm hộ mình những gì.
2. **Luôn có ví dụ số tính tay.** Bài 3.3 và 3.4 dùng **cùng một mạng 2–2–1 với cùng bộ số**. Bạn tính forward xong thì dùng luôn kết quả đó để tính backward, không phải làm quen lại con số mới.
3. **Biểu đồ loss là "điện tâm đồ" của mô hình.** Từ bài 3.5 trở đi, mọi bài có code huấn luyện đều phải vẽ đường loss train/validation (đã hẹn ở bài 1.5 và 1.9).
4. **Kiểm tra trước khi huấn luyện lâu.** Dạy thói quen của người làm thật: in `.shape`, kiểm tra gradient bằng số (bài 3.4), cố tình cho mô hình học thuộc 1 batch (bài 3.9), cố định seed.
5. **Deep Learning không phải lúc nào cũng thắng.** Project 2 có phần so sánh MLP với LightGBM trên dữ liệu bảng (Giai đoạn 2), để người học biết khi nào **không** cần Deep Learning.
6. **Ba bài tổng quan (3.10–3.12) chỉ dạy trực giác.** Mỗi bài trả lời được: kiến trúc này sinh ra để giải quyết vấn đề gì, ý tưởng cốt lõi là gì, chạy thử một ví dụ nhỏ. Phần chuyên sâu để dành cho nhánh CV/NLP.

---

## 3. Bản đồ phụ thuộc giữa các bài

```
 GĐ1: 1.8 Ma trận ─┐   1.9 Gradient Descent ─┐   GĐ2: 2.4 Logistic, 2.6 Regularization
                   ▼                          ▼
   3.1 Perceptron ──► 3.2 MLP & Activation ──► 3.3 Forward ──► 3.4 Backprop
                                                                  │
                         ┌────────────────────────────────────────┘
                         ▼
   3.5 Loss & Optimizer ──► 3.6 Batch/Epoch ──► 3.7 Dropout/BN/Early Stopping
                                                                  │
                    ── mạch NumPy "mini_nn" kết thúc ─────────────┘
                         ▼
   3.8 PyTorch Tensor/Autograd/GPU ──► 3.9 Dataset/DataLoader/Train loop
                                                │
               ┌────────────────┬───────────────┼────────────────┐
               ▼                ▼               ▼                ▼
          3.10 CNN        3.11 RNN/LSTM   3.12 Attention   3.13 PROJECT 2
               │                │               │
               ▼                └───────┬───────┘
          Nhánh CV (CV1–CV4)       Nhánh NLP (NLP1–NLP4)
```

---

## 4. Lịch học theo tuần

| Tuần | Bài | Số buổi | Mốc kiểm tra cuối tuần |
|---|---|---|---|
| **10** | 3.1, 3.2, 3.3 | 4 | Tính tay forward của mạng 2–2–1. Hàm `forward()` bằng NumPy chạy đúng. |
| **11** | 3.4, 3.5 | 4 | `mini_nn` tự học được bài toán XOR và make_moons. Kiểm tra gradient bằng số đạt. |
| **12** | 3.6, 3.7, **Ôn tập** | 4 | `mini_nn` hoàn chỉnh: mini-batch + Adam + Dropout + Early Stopping. Làm bài mini-check giữa giai đoạn. |
| **13** | 3.8, 3.9, 3.10 | 5 | Viết lại `mini_nn` bằng PyTorch. Huấn luyện mô hình hồi quy giá nhà bằng PyTorch trên GPU. |
| **14** | 3.11, 3.12, 3.13 | 5 | Nộp Project 2. Làm bài kiểm tra **KẾT THÚC GIAI ĐOẠN 3**. |

**Buổi ôn tập (tuần 12):** không học bài mới. Tự viết lại `mini_nn` từ đầu, không nhìn bài cũ, trong 90 phút. Chỗ nào bị kẹt thì quay lại học lại bài đó trước khi sang PyTorch.

---

## 5. Chi tiết từng bài

> Mỗi bài ghi: hình thức mở đầu (luân phiên, không trùng hai bài liền nhau), nội dung chính, code chính, dữ liệu, các lời hẹn từ bài trước phải giữ, và **đầu ra kiểm chứng** (làm được cái này mới qua bài).

### Bài 3.1 – Perceptron: nơ-ron nhân tạo đầu tiên (1 buổi)

- **Mở đầu:** *Câu chuyện.* Năm 1958, Frank Rosenblatt giới thiệu Perceptron, được báo chí kỳ vọng như một "bộ não điện tử". Rồi một bài toán rất nhỏ (XOR) làm nó bế tắc.
- **Nội dung chính:**
  - Nơ-ron sinh học và nơ-ron nhân tạo: đầu vào, trọng số (weight), độ lệch (bias), tổng có trọng số, hàm bậc thang.
  - Perceptron = một phép nhân vector `w·x + b` (nối lại bài 1.8) cộng một ngưỡng.
  - Quy tắc học của Perceptron: sai thì nhích trọng số. Tính tay 3–4 bước với cổng AND.
  - Ranh giới quyết định là một đường thẳng, so sánh với Logistic Regression (bài 2.4).
  - Giới hạn: XOR không chia được bằng một đường thẳng (chỉ nêu vấn đề, cách giải để dành cho bài 3.2).
- **Code chính:** class `Perceptron` bằng NumPy, học AND/OR. Vẽ ranh giới quyết định. Thử XOR và quan sát nó thất bại.
- **Dữ liệu:** bảng chân trị AND/OR/XOR, dữ liệu 2 chiều tự tạo.
- **Giữ lời hẹn:** bài 0.1 và bài 1.8 ("một nơ-ron trong mạng nơ-ron").
- **Đầu ra kiểm chứng:** giải thích được vì sao Perceptron học được AND nhưng không học được XOR.

### Bài 3.2 – MLP & Activation Function (2 buổi)

- **Mở đầu:** *Đố vui trước khi học.* "Dùng 2 đường thẳng, bạn có tách được XOR không?"
- **Nội dung chính:**
  - Ghép nhiều nơ-ron thành lớp: input layer, hidden layer, output layer. Ký hiệu kích thước của từng ma trận `W`.
  - Vì sao phải có hàm phi tuyến: chồng nhiều lớp tuyến tính lên nhau vẫn chỉ ra một hàm tuyến tính (chứng minh bằng ví dụ số).
  - Các hàm kích hoạt: Sigmoid, Tanh, ReLU (và Leaky ReLU). Vẽ đồ thị và đồ thị đạo hàm của từng hàm.
  - **Softmax** cho bài toán nhiều lớp: tính tay với 3 lớp, nối lại `argmax` (bài 1.3).
  - Bảng chọn nhanh: lớp ẩn dùng ReLU. Lớp ra: hồi quy để tuyến tính, nhị phân dùng sigmoid, nhiều lớp dùng softmax.
- **Code chính:** đặt trọng số bằng tay cho mạng 2–2–1 để giải XOR. Hàm `relu`, `sigmoid`, `softmax` viết bằng NumPy, có xử lý tràn số cho softmax (trừ đi giá trị max).
- **Dữ liệu:** XOR, `make_moons`, `make_circles` (sklearn).
- **Giữ lời hẹn:** bài 2.4 ("softmax sẽ học kỹ ở bài 3.2"), bài 1.8 ("mạng nơ-ron là chuỗi phép nhân ma trận").
- **Đầu ra kiểm chứng:** với một mạng cho trước, viết được kích thước (shape) của mọi ma trận trọng số, và chọn đúng hàm kích hoạt cho lớp ra.

### Bài 3.3 – Forward Propagation bằng ví dụ số (1 buổi)

- **Mở đầu:** *Mini-game đoán kết quả.* Cho một mạng 2–2–1 với bộ trọng số cụ thể. Người học đoán đầu ra trước, sau đó tính tay để kiểm tra.
- **Nội dung chính:**
  - Tính từng lớp: `z = W·x + b`, sau đó `a = f(z)`. Lập bảng giá trị trung gian cho từng nơ-ron.
  - Từ 1 mẫu sang cả batch: xếp các mẫu thành ma trận `X`. Một phép nhân ma trận tính được cả batch (vector hóa, nối lại bài 1.3).
  - Đếm số tham số của mạng: `(số đầu vào × số nơ-ron) + số bias`.
  - Tính loss của dự đoán vừa ra (MSE cho 1 mẫu) để chuẩn bị cho bài 3.4.
- **Code chính:** hàm `forward(X, params)` trả về cả các giá trị trung gian (cache). So kết quả với số tính tay.
- **Ví dụ số cố định:** chọn sẵn một bộ `W1, b1, W2, b2` và 1 mẫu `x`, **dùng lại y nguyên ở bài 3.4**.
- **Đầu ra kiểm chứng:** tính tay forward khớp với code đến 4 chữ số thập phân.

### Bài 3.4 – Backpropagation bằng ví dụ số (2 buổi)

- **Mở đầu:** *So sánh ví von.* Dây chuyền làm bánh ra một mẻ bánh hỏng. Phải truy ngược xem mỗi khâu chịu bao nhiêu phần lỗi để chỉnh đúng khâu đó.
- **Nội dung chính:**
  - Ôn quy tắc chuỗi (bài 1.9) bằng đồ thị tính toán (computational graph) đơn giản.
  - Backward trên chính mạng 2–2–1 của bài 3.3: tính `∂L/∂W2`, `∂L/∂b2`, rồi lùi về `∂L/∂W1`, `∂L/∂b1`. Lập bảng từng bước.
  - Cập nhật trọng số một bước, forward lại và thấy loss giảm.
  - Dạng ma trận của backprop cho cả batch.
  - **Gradient checking:** so gradient tính bằng công thức với gradient tính bằng số `(L(w+ε) − L(w−ε)) / 2ε`.
  - Hiện tượng gradient biến mất (vanishing gradient) với sigmoid: nhân nhiều số nhỏ hơn 0,25. Đây là lý do ReLU phổ biến.
- **Code chính:** hàm `backward(cache, y)` cho `mini_nn`. Hàm `grad_check()`. Huấn luyện mạng giải XOR từ trọng số ngẫu nhiên.
- **Giữ lời hẹn:** bài 1.9 ("quy tắc chuỗi là nền tảng của Backpropagation").
- **Đầu ra kiểm chứng:** gradient check có sai số tương đối nhỏ hơn 1e-6. `mini_nn` tự học được XOR.

### Bài 3.5 – Loss, Optimizer (SGD, Momentum, Adam), Learning Rate (2 buổi)

- **Mở đầu:** *Mô phỏng phỏng vấn.* "Vì sao phân loại lại dùng Cross-Entropy chứ không dùng MSE? Khi nào bạn chọn Adam, khi nào chọn SGD?"
- **Nội dung chính:**
  - Loss: MSE/MAE cho hồi quy (nối bài 2.3). Binary Cross-Entropy (chính là Log Loss ở bài 2.4). Categorical Cross-Entropy đi kèm softmax.
  - Vì sao MSE + sigmoid học chậm khi phân loại (so sánh độ lớn gradient bằng số).
  - Optimizer: SGD, Momentum (ví von quả bóng lăn có quán tính), RMSProp (nói ngắn), Adam. Viết công thức cập nhật và giải thích từng ký hiệu.
  - Learning rate: quá lớn thì loss dao động hoặc tăng vọt, quá nhỏ thì học rất chậm. Giới thiệu cách giảm learning rate theo thời gian (step decay, cosine) ở mức khái niệm.
  - **Đọc biểu đồ loss:** 4 dạng điển hình (học tốt, learning rate quá lớn, learning rate quá nhỏ, overfitting).
- **Code chính:** thêm các class `SGD`, `Momentum`, `Adam` vào `mini_nn`. Vẽ đường đi của 3 optimizer trên mặt loss 2D (contour). Huấn luyện make_moons với 3 mức learning rate và so sánh.
- **Giữ lời hẹn:** bài 1.5 (vẽ loss qua từng vòng), bài 1.9 (chọn learning rate), bài 2.4 (Log Loss).
- **Đầu ra kiểm chứng:** nhìn một biểu đồ loss, đọc được đang xảy ra vấn đề gì và nêu cách sửa.

### Bài 3.6 – Batch, Mini-batch, Epoch (1 buổi)

- **Mở đầu:** *Bảng so sánh.* Ba kiểu ôn thi: đọc hết cả cuốn sách rồi mới tự kiểm tra, kiểm tra sau từng trang, hoặc kiểm tra sau từng chương.
- **Nội dung chính:**
  - Batch GD, Stochastic GD, Mini-batch GD: ưu và nhược của từng cách về tốc độ, độ ồn của loss, bộ nhớ.
  - Thuật ngữ: epoch, iteration (step), batch size. Công thức `số step mỗi epoch = ⌈N / batch_size⌉`, tính thử với N = 60.000.
  - Vì sao phải xáo trộn dữ liệu mỗi epoch.
  - Batch size và bộ nhớ GPU. Các giá trị hay dùng: 32, 64, 128.
- **Code chính:** hàm `iterate_minibatches()` có xáo trộn. So sánh đường loss khi dùng batch size 1, 32 và toàn bộ dữ liệu.
- **Giữ lời hẹn:** bài 1.9 ("epoch = một lần duyệt hết dữ liệu").
- **Đầu ra kiểm chứng:** tính đúng số step mỗi epoch, giải thích vì sao đường loss của mini-batch "rung" nhưng vẫn đi xuống.

### Bài 3.7 – Dropout, Batch Normalization, Early Stopping (2 buổi)

- **Mở đầu:** *Tìm lỗi trong code.* Một đoạn huấn luyện cho train accuracy 100% nhưng validation chỉ 70%. Đoạn code có 3 lỗi, hãy tìm ra.
- **Nội dung chính:**
  - Nhắc lại overfitting và regularization L1/L2 (bài 2.6). Trong Deep Learning, L2 có tên gọi là weight decay.
  - **Dropout:** ví von đội bóng tập luyện mà mỗi buổi ngẫu nhiên vắng vài người. Dropout hoạt động khác nhau lúc train và lúc dự đoán (inverted dropout).
  - **Batch Normalization:** chuẩn hóa ngay bên trong mạng (nối lại bài 1.11). Giúp học nhanh hơn, ổn định hơn. Cũng khác nhau lúc train và lúc dự đoán.
  - **Early Stopping:** theo dõi validation loss, có tham số `patience`, giữ lại trọng số tốt nhất.
  - Khởi tạo trọng số: vì sao không khởi tạo tất cả bằng 0. Giới thiệu Xavier/He ở mức trực giác.
  - Bảng chẩn đoán: triệu chứng → nguyên nhân → công cụ sửa.
- **Code chính:** thêm `Dropout` và `EarlyStopping` vào `mini_nn` (BatchNorm chỉ minh họa forward). Thí nghiệm có và không có regularization trên một tập dữ liệu nhỏ dễ overfit.
- **Đầu ra kiểm chứng:** `mini_nn` hoàn chỉnh. Giải thích được vì sao phải phân biệt chế độ train và eval (chuẩn bị cho `model.train()`/`model.eval()` ở bài 3.9).

### 🔁 Buổi ôn tập giữa giai đoạn (tuần 12)

- Viết lại `mini_nn` từ đầu trong 90 phút, không xem bài cũ.
- Mini-check 10 câu: tính tay forward/backward, đọc biểu đồ loss, chọn hàm kích hoạt và loss cho bài toán.
- Đạt dưới 7/10 thì học lại bài 3.3–3.5 trước khi sang PyTorch.

### Bài 3.8 – PyTorch: Tensor, Autograd, dùng GPU (2 buổi)

- **Mở đầu:** *Thử thách có tính giờ.* Nhân hai ma trận 4000×4000 bằng NumPy, bằng PyTorch trên CPU và bằng PyTorch trên GPU. Cách nào nhanh nhất?
- **Nội dung chính:**
  - Tensor so với mảng NumPy: tạo tensor, `dtype`, `shape`, `reshape`/`view`, broadcasting, chuyển qua lại giữa NumPy và tensor.
  - Thiết bị (device): `cuda` hay `cpu`, `.to(device)`, lỗi khi hai tensor nằm ở hai thiết bị khác nhau. Bật GPU trên Colab (nối bài 0.2).
  - **Autograd:** `requires_grad`, `.backward()`, `.grad`, gradient bị cộng dồn nên phải `zero_grad`, `torch.no_grad()`, `.detach()`, `.item()`.
  - Kiểm chứng: dùng autograd tính lại gradient của mạng 2–2–1 bài 3.4. Kết quả phải khớp với bảng tính tay.
  - Các lỗi kinh điển: sai shape, sai dtype (float64 với float32), sai device. Cách đọc thông báo lỗi.
- **Code chính:** viết lại `mini_nn` bằng tensor + autograd (vẫn tự cập nhật trọng số bằng tay). Đo thời gian chạy CPU và GPU.
- **Giữ lời hẹn:** bài 0.2 (GPU, `import torch`), bài 1.8 (lỗi shape, "in `.shape` trước"), bài 1.9 ("PyTorch tự tính đạo hàm").
- **Đầu ra kiểm chứng:** gradient từ autograd khớp với bảng tính tay ở bài 3.4. Tự sửa được 3 loại lỗi shape/dtype/device.

### Bài 3.9 – PyTorch: Dataset/DataLoader, vòng lặp huấn luyện, lưu/tải mô hình (2 buổi)

- **Mở đầu:** *Câu chuyện.* Một mô hình chạy suốt 8 tiếng trên Colab thì bị ngắt kết nối, mất sạch kết quả vì không lưu checkpoint.
- **Nội dung chính:**
  - `nn.Module`, `nn.Linear`, `nn.Sequential`. Đếm tham số bằng code, so với số đếm tay ở bài 3.3.
  - `Dataset` (`__len__`, `__getitem__`) và `DataLoader` (`batch_size`, `shuffle`). Nối lại kiến thức class ở bài 1.2.
  - **Vòng lặp huấn luyện 5 bước:** forward → tính loss → `zero_grad` → `backward` → `step`. Vòng đánh giá dùng `model.eval()` và `torch.no_grad()`.
  - Hàm loss và optimizer có sẵn: `nn.MSELoss`, `nn.CrossEntropyLoss` (nhận **logits**, không cần softmax trước), `torch.optim.Adam`, tham số `weight_decay`.
  - Lưu và tải: `state_dict`, checkpoint gồm mô hình + optimizer + epoch. Lưu lại mô hình có validation tốt nhất.
  - Thói quen của người làm thật: cố định seed, **cho mô hình học thuộc 1 batch** để kiểm tra code, ghi log từng thí nghiệm ra file CSV (chuẩn bị cho MLflow ở bài C.5).
- **Code chính:** hàm `train_one_epoch()` và `evaluate()` dùng lại được cho mọi bài sau. Huấn luyện MLP hồi quy trên **California Housing** (dataset quen thuộc từ bài 1.12/2.19). Có chuẩn hóa dữ liệu, Early Stopping, lưu và tải lại checkpoint.
- **Đầu ra kiểm chứng:** một bộ khung huấn luyện (template) chạy được, có thể dùng lại cho Project 2. MAE trên California Housing ở mức tương đương Linear Regression hoặc tốt hơn.

### Bài 3.10 – Tổng quan CNN (1 buổi)

- **Mở đầu:** *Mini-game.* Dịch chữ số "7" sang phải 3 pixel. Đoán xem MLP còn nhận ra không.
- **Nội dung chính (mức trực giác):**
  - Vấn đề của MLP với ảnh: quá nhiều tham số, làm mất cấu trúc không gian của ảnh.
  - Bộ lọc (kernel) trượt trên ảnh: tính tay một phép tích chập 3×3 trên ảnh 5×5. Pooling.
  - Hai ý tưởng chính: dùng chung trọng số và chỉ nhìn vùng lân cận. Lớp đầu học cạnh, các lớp sau học hình dạng.
  - So sánh số tham số giữa CNN nhỏ và MLP trên ảnh 28×28.
- **Code chính:** dùng `nn.Conv2d` trên một ảnh mẫu, hiển thị các feature map. Chạy thử một CNN 2 lớp trên MNIST trong vài epoch (không tinh chỉnh).
- **Dẫn sang:** CV1 (xử lý ảnh), CV2.1 (học kỹ Convolution và Pooling).
- **Đầu ra kiểm chứng:** giải thích được vì sao CNN hợp với ảnh hơn MLP.

### Bài 3.11 – Tổng quan RNN/LSTM (1 buổi)

- **Mở đầu:** *So sánh ví von.* Đọc truyện mà quên câu trước thì không hiểu câu sau. Mô hình cũng cần một kiểu "trí nhớ".
- **Nội dung chính (mức trực giác):**
  - Dữ liệu dạng chuỗi: văn bản, giọng nói, chuỗi doanh số theo ngày. Thứ tự các phần tử mang ý nghĩa.
  - RNN: trạng thái ẩn (hidden state) được truyền qua từng bước. Tính tay 3 bước với các số vô hướng.
  - Chuỗi càng dài, gradient càng dễ biến mất (nối bài 3.4). LSTM/GRU dùng các "cổng" để chọn nhớ gì, quên gì (chỉ học ý tưởng).
  - Giới hạn: phải xử lý tuần tự nên chậm. Đây là động lực ra đời của Attention.
- **Code chính:** `nn.LSTM` dự đoán bước tiếp theo của một chuỗi hình sin có nhiễu (hoặc chuỗi doanh số giả lập).
- **Dẫn sang:** NLP2.3 (RNN, LSTM, GRU cho văn bản).
- **Đầu ra kiểm chứng:** giải thích được hidden state là gì, và vì sao LSTM nhớ được chuỗi dài hơn RNN thường.

### Bài 3.12 – Tổng quan Attention/Transformer (1 buổi)

- **Mở đầu:** *Đố vui.* "Cho thêm đường vào cà phê" và "Con đường này rất đông xe". Cùng một chữ "đường", làm sao mô hình biết câu nào đang nói về thứ gì?
- **Nội dung chính (mức trực giác):**
  - Attention: mỗi từ "nhìn" sang các từ khác và chọn xem nên chú ý vào đâu. Ví von Query–Key–Value như tra cứu thư viện.
  - Tính tay scaled dot-product attention với 3 token, vector 2 chiều: điểm số → softmax (bài 3.2) → trung bình có trọng số.
  - Transformer xử lý song song cả chuỗi, khác RNN. Vì vậy cần positional encoding (chỉ nêu ý tưởng).
  - Bản đồ họ mô hình: BERT (hiểu), GPT (sinh), ViT (ảnh). Đây là lý do cả hai nhánh CV và NLP đều dẫn tới Transformer.
- **Code chính:** attention viết bằng NumPy, so với `nn.MultiheadAttention`. Vẽ heatmap trọng số attention.
- **Dẫn sang:** NLP3.1–3.2 (Attention và Transformer chi tiết), [CV6.1 (Vision Transformer)](../giai_doan_cv6/bai_cv6.01_vision_transformer.md).
- **Đầu ra kiểm chứng:** tính tay được ma trận attention cho 3 token. Biết mình muốn chọn nhánh CV hay NLP và có lý do.

### Bài 3.13 – Project 2: Phân loại chữ số viết tay MNIST (3 buổi)

- **Mở đầu:** *Nhập vai nhận dự án.* Một công ty số hóa phiếu khảo sát viết tay cần một mô hình đọc chữ số trong các ô mã.
- **Chia buổi:**
  - **Buổi 1 – Dữ liệu và mốc so sánh:** tải MNIST bằng `torchvision`, làm EDA nhanh (phân bố các lớp, xem ảnh mẫu), chia train/validation/test. Mốc: Logistic Regression của sklearn trên 784 pixel.
  - **Buổi 2 – MLP và thí nghiệm:** dùng bộ khung từ bài 3.9. Thử ít nhất 4 cấu hình (số lớp, Dropout, BatchNorm, optimizer và learning rate), ghi log vào CSV, chọn mô hình theo validation. Mục tiêu: test accuracy ≥ 97%.
  - **Buổi 3 – Phân tích và bàn giao:** confusion matrix (bài 2.5), xem các ảnh bị đoán sai, viết hàm `predict(image)`, lưu checkpoint, viết README.
- **Phần mở rộng (chọn 1):**
  - (a) CNN nhỏ từ bài 3.10, mục tiêu ≥ 98,5%, so sánh số tham số với MLP.
  - (b) Chạy lại trên Fashion-MNIST và so sánh độ khó với MNIST.
  - (c) **MLP so với LightGBM** trên dữ liệu tín dụng của Project 1 (bài 2.19), rút ra kết luận khi nào nên dùng Deep Learning.
- **Cấu trúc repo hướng tới triển khai:** tách code ra khỏi notebook (`src/data.py`, `src/model.py`, `src/train.py`) để chuẩn bị cho Phần C.
- **Giữ lời hẹn:** bài 1.3 (`argmax` chọn lớp), bài 1.8 (ảnh 28×28 = 784 số).
- **Đề chi tiết, rubric 100 điểm, milestone, README mẫu:** sinh bằng lệnh **KẾT THÚC GIAI ĐOẠN 3**.

---

## 6. Ma trận "lời hẹn" cần giữ

Các bài trước đã hứa "sẽ học kỹ ở bài 3.x". Khi tạo từng bài, phải kiểm tra lại bảng này để nội dung khớp.

| Bài đã hẹn | Nội dung đã hứa | Bài giữ lời |
|---|---|---|
| 0.1 | Mạng nơ-ron học kỹ ở bài 3.1–3.4 | 3.1–3.4 |
| 0.2 | GPU, `import torch` | 3.8 |
| 1.3 | `argmax` chọn lớp có xác suất cao nhất | 3.2, 3.13 |
| 1.5 | Vẽ loss qua từng vòng huấn luyện | 3.5 |
| 1.8 | Một nơ-ron = phép nhân vector; mạng = chuỗi phép nhân ma trận; lỗi shape trong PyTorch; ảnh 28×28 | 3.1, 3.2–3.3, 3.8, 3.13 |
| 1.9 | Backprop dựa trên quy tắc chuỗi; chọn learning rate; epoch; PyTorch tự tính đạo hàm | 3.4, 3.5, 3.6, 3.8 |
| 2.4 | Softmax; Log Loss là loss của mạng phân loại | 3.2, 3.5 |
| 2.11 | Ảnh, âm thanh, văn bản dài thì dùng Deep Learning | 3.10–3.12 |

---

## 7. Luân phiên hình thức mở đầu

| 3.1 | 3.2 | 3.3 | 3.4 | 3.5 | 3.6 | 3.7 | 3.8 | 3.9 | 3.10 | 3.11 | 3.12 | 3.13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Câu chuyện | Đố vui | Mini-game | Ví von | Phỏng vấn | Bảng so sánh | Tìm lỗi | Tính giờ | Câu chuyện | Mini-game | Ví von | Đố vui | Nhập vai |

---

## 8. Rủi ro thường gặp và cách phòng

| Rủi ro | Dấu hiệu | Cách phòng |
|---|---|---|
| "Ngợp" toán ở bài 3.4 | Đọc ký hiệu đạo hàm riêng thấy sợ | Luôn tính trên bảng số trước, công thức sau. Dùng một mạng nhỏ duy nhất xuyên suốt. |
| Học thuộc vòng lặp PyTorch mà không hiểu | Sửa code là lỗi | Bài 3.8 bắt buộc viết lại `mini_nn`, đối chiếu từng bước với bản NumPy. |
| Hết quota GPU trên Colab | Không kết nối được GPU | Bài 3.1–3.7 chỉ cần CPU. Chỉ bật GPU từ bài 3.8. Lưu checkpoint lên Google Drive. |
| Ba bài tổng quan bị kéo quá sâu | Một bài vượt quá 1 buổi | Giữ đúng phạm vi: vấn đề → ý tưởng → một ví dụ chạy thử. Phần sâu ghi "sẽ học kỹ ở bài CV2.1 / NLP2.3 / NLP3.1". |
| Nghĩ rằng Deep Learning luôn tốt hơn | Dùng MLP cho mọi dữ liệu bảng | Project 2, phần mở rộng (c). |

---

## 9. Checklist sẵn sàng rẽ nhánh CV/NLP

- [ ] Tính tay được forward và backward cho mạng 2–2–1.
- [ ] Tự viết `mini_nn` bằng NumPy học được make_moons.
- [ ] Chọn đúng hàm kích hoạt lớp ra và hàm loss cho hồi quy, phân loại nhị phân, phân loại nhiều lớp.
- [ ] Đọc biểu đồ loss và chẩn đoán được 4 dạng điển hình.
- [ ] Giải thích được SGD, Momentum, Adam khác nhau thế nào.
- [ ] Viết vòng lặp huấn luyện PyTorch mà không cần nhìn mẫu.
- [ ] Biết khi nào gọi `model.train()`, `model.eval()`, `torch.no_grad()`, `zero_grad()`.
- [ ] Lưu và tải được checkpoint, huấn luyện tiếp từ checkpoint.
- [ ] Project 2 đạt test accuracy ≥ 97%, có README trên GitHub.
- [ ] Nói được bằng 1 câu: CNN, RNN và Transformer mỗi loại giải quyết vấn đề gì.

**Bài tiếp theo sau giai đoạn này:** CV1.1 (nhánh CV) hoặc NLP1.1 (nhánh NLP).
