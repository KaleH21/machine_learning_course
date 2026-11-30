# LỘ TRÌNH HỌC MACHINE LEARNING → CV / NLP → TRIỂN KHAI

> Cách dùng: gõ **TẠO BÀI [mã bài]** (ví dụ `TẠO BÀI 1.3`) để nhận nội dung từng bài.
> Số trong ngoặc = số buổi dự kiến (1 buổi ≈ 1,5–2 giờ).

## Bảng tổng quan

| Giai đoạn | Số bài | Tên từng bài | Kỹ năng đạt được | Project |
|---|---|---|---|---|
| **0. Làm quen** (Tuần 1) | 2 | **0.1** AI, ML, DL khác nhau thế nào – bản đồ các lĩnh vực AI (1)<br>**0.2** Cài đặt Python, Jupyter, Colab, Git, venv/conda – notebook đầu tiên (2) | Hiểu bức tranh tổng thể; có môi trường làm việc; chạy được notebook | — |
| **1. Python cho ML & Data Science** (Tuần 2–4) | 12 | **1.1** Python cốt lõi: biến, list, dict, vòng lặp, comprehension (2)<br>**1.2** Python cốt lõi: hàm, class, đọc/ghi file (2)<br>**1.3** NumPy: mảng và phép toán vector hóa (3)<br>**1.4** Pandas: đọc, lọc, nhóm, nối dữ liệu (4)<br>**1.5** Matplotlib/Seaborn: vẽ biểu đồ để "nhìn" dữ liệu (3)<br>**1.6** Làm sạch dữ liệu: dữ liệu thiếu, outlier, encoding (2)<br>**1.7** Thống kê mô tả: trung bình, trung vị, phương sai, phân phối, tương quan (2)<br>**1.8** Toán: vector và ma trận (2)<br>**1.9** Toán: đạo hàm, gradient, Gradient Descent (2)<br>**1.10** Toán: xác suất cơ bản (1)<br>**1.11** Chuẩn hóa dữ liệu, chia train/validation/test (1)<br>**1.12** Mini project EDA trên dataset thật (2) | Thao tác dữ liệu bằng Python; làm sạch và trực quan hóa; hiểu phần toán cần cho ML | **EDA** một dataset thật (ví dụ: giá nhà) |
| **2. ML cổ điển** (Tuần 5–9) | 19 | **2.1** Supervised vs Unsupervised; quy trình một dự án ML; nhập môn Scikit-learn (1)<br>**2.2** Linear Regression & Loss Function (2)<br>**2.3** Đánh giá hồi quy: MAE, MSE, RMSE, R² (1)<br>**2.4** Logistic Regression (2)<br>**2.5** Đánh giá phân loại: Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC (2)<br>**2.6** Bias–Variance, Overfitting/Underfitting, Regularization L1/L2 (2)<br>**2.7** KNN (1)<br>**2.8** Naive Bayes – lọc email spam (1)<br>**2.9** Decision Tree (2)<br>**2.10** Random Forest (1)<br>**2.11** Gradient Boosting: XGBoost/LightGBM (2)<br>**2.12** SVM (2)<br>**2.13** K-Means (1)<br>**2.14** DBSCAN (1)<br>**2.15** PCA (2)<br>**2.16** Feature Engineering (2)<br>**2.17** Pipeline & Cross-validation (1)<br>**2.18** Tinh chỉnh tham số: Grid/Random Search (1)<br>**2.19** Project 1 (3) | Chọn đúng thuật toán cho bài toán; huấn luyện, đánh giá, tinh chỉnh mô hình bằng Scikit-learn; nhận ra và xử lý overfitting | **Project 1:** dự đoán giá nhà (hồi quy) + chấm điểm tín dụng (phân loại) |
| **3. Deep Learning nền tảng** (Tuần 10–14) | 13 | **3.1** Perceptron – nơ-ron nhân tạo đầu tiên (1)<br>**3.2** MLP & Activation Function (2)<br>**3.3** Forward Propagation bằng ví dụ số (1)<br>**3.4** Backpropagation bằng ví dụ số (2)<br>**3.5** Loss, Optimizer (SGD, Momentum, Adam), Learning Rate (2)<br>**3.6** Batch, Mini-batch, Epoch (1)<br>**3.7** Dropout, Batch Normalization, Early Stopping (2)<br>**3.8** PyTorch: Tensor, Autograd, dùng GPU (2)<br>**3.9** PyTorch: Dataset/DataLoader, vòng lặp huấn luyện, lưu/tải mô hình (2)<br>**3.10** Tổng quan CNN (1)<br>**3.11** Tổng quan RNN/LSTM (1)<br>**3.12** Tổng quan Attention/Transformer (1)<br>**3.13** Project 2 (3) | Hiểu mạng nơ-ron học như thế nào; tự viết vòng lặp huấn luyện PyTorch; sẵn sàng rẽ nhánh CV/NLP | **Project 2:** mạng nơ-ron phân loại chữ số viết tay (MNIST) |
| **CV1. Xử lý ảnh số và đặc trưng cổ điển** | 11 | [CV1.1–CV1.11](#cv1) · 20 buổi | Tách vật bằng quy tắc ảnh, ghép điểm và kiểm tra một phép biến đổi. | Project CV-1 |
| **CV2. Học đặc trưng và phân loại ảnh** | 10 | [CV2.1–CV2.10](#cv2) · 19 buổi | Xây mô hình phân loại, đối chứng thay đổi và đọc lỗi theo lớp. | Project CV-2 |
| **CV3. Phát hiện và theo dõi đối tượng** | 10 | [CV3.1–CV3.10](#cv3) · 20 buổi | Khoanh vật theo lớp, liên kết qua video và định lượng lỗi ở cả hai bước. | Project CV-3 |
| **CV4. Phân đoạn và dự đoán theo pixel** | 7 | [CV4.1–CV4.7](#cv4) · 15 buổi | Tạo mặt nạ, định lượng chất lượng theo pixel và chọn phương pháp phân đoạn phù hợp. | Project CV-4 |
| **CV5. Hình học camera và thị giác 3D** | 9 | [CV5.1–CV5.9](#cv5) · 19 buổi | Hiệu chuẩn camera, ước lượng tư thế và tái tạo hình học từ nhiều ảnh. | Project CV-5 |
| **CV6. Mô hình nền tảng, hiểu video và sinh ảnh** | 8 | [CV6.1–CV6.8](#cv6) · 17 buổi | Dùng biểu diễn ảnh đã học, kết nối ảnh với văn bản và kiểm tra chất lượng theo tác vụ. | Project CV-6 |
| **CV7. Chuyên đề ứng dụng và triển khai Computer Vision** | 8 | [CV7.1–CV7.8](#cv7) · 18 buổi | Đo chất lượng trên dữ liệu thật và vận hành được hệ thống trong điều kiện sử dụng. | Đồ án tổng hợp CV |
| **NLP1. Xử lý văn bản cơ bản** (Tuần 15–16) | 5 | **NLP1.1** Tokenization & tách từ tiếng Việt (1)<br>**NLP1.2** Stopwords, chuẩn hóa văn bản (1)<br>**NLP1.3** Bag of Words, TF-IDF (2)<br>**NLP1.4** Phân loại văn bản bằng ML cổ điển (1)<br>**NLP1.5** Project NLP-1 (2) | Biến văn bản tiếng Việt thành số; phân loại văn bản | **Project NLP-1:** phân loại cảm xúc bình luận sản phẩm |
| **NLP2. Word Embedding & mô hình chuỗi** (Tuần 17–18) | 4 | **NLP2.1** Word2Vec (2)<br>**NLP2.2** GloVe, FastText (1)<br>**NLP2.3** RNN, LSTM, GRU cho văn bản (2)<br>**NLP2.4** Seq2Seq (2) | Hiểu cách máy "hiểu nghĩa" từ; xử lý dữ liệu chuỗi | — |
| **NLP3. Transformer & mô hình ngôn ngữ** (Tuần 19–21) | 8 | **NLP3.1** Attention & Self-Attention chi tiết (2)<br>**NLP3.2** Kiến trúc Transformer (2)<br>**NLP3.3** BERT vs GPT (1)<br>**NLP3.4** Hugging Face: dùng mô hình có sẵn (1)<br>**NLP3.5** Fine-tuning cho phân loại văn bản (2)<br>**NLP3.6** Fine-tuning cho NER và hỏi đáp (2)<br>**NLP3.7** Mô hình tiếng Việt: PhoBERT và các mô hình khác (1)<br>**NLP3.8** Project NLP-2 (3) | Dùng và fine-tune Transformer cho bài toán tiếng Việt | **Project NLP-2:** fine-tune mô hình cho một bài toán tiếng Việt |
| **NLP4. LLM ứng dụng** (Tuần 22–23) | 7 | **NLP4.1** Prompt Engineering (1)<br>**NLP4.2** Embedding & Vector Database (1)<br>**NLP4.3** RAG (2)<br>**NLP4.4** Fine-tuning hiệu quả với LoRA (2)<br>**NLP4.5** Đánh giá LLM (1)<br>**NLP4.6** AI Agent cơ bản (1)<br>**NLP4.7** Project NLP-3 (3) | Xây ứng dụng LLM trên dữ liệu riêng; biết khi nào prompt, RAG hay fine-tune | **Project NLP-3:** chatbot hỏi đáp trên tài liệu riêng (RAG) |
| **C. Triển khai sản phẩm** (sau chặng chuyên sâu đã chọn) | 9 | **C.1** Đóng gói mô hình: TorchScript/ONNX (1)<br>**C.2** Model serving với FastAPI (2)<br>**C.3** Giao diện: Streamlit/Gradio hoặc React dashboard (2)<br>**C.4** Thời gian thực: video stream, WebSocket, streaming câu trả lời LLM (2)<br>**C.5** Logging, cấu hình, theo dõi thí nghiệm (MLflow/W&B) (1)<br>**C.6** Tối ưu inference: quantization, batching (2)<br>**C.7** Docker (2)<br>**C.8** Triển khai cloud, MLOps, CI/CD (2)<br>**C.9** Project cuối (4) | Đưa mô hình thành sản phẩm chạy thật, theo dõi và cập nhật được | **Project cuối:** ứng dụng AI hoàn chỉnh (CV, NLP hoặc kết hợp) |

## Kiểm tra đầu ra nền tảng chung

Sau Project 3.13, làm [bài kiểm tra đầu ra Giai đoạn 0–3](bai_hoc/giai_doan_3/kiem_tra_dau_ra_nen_tang.md) trước khi rẽ nhánh CV/NLP. Bài kiểm tra gồm trắc nghiệm, tự luận ngắn, tìm lỗi rò rỉ và project huấn luyện từ notebook trống.

Các chuyên đề tự chọn sau nền tảng gồm hệ gợi ý, đối ngẫu SVM và GAN. Hoàn thành phần chung và chọn nhánh theo mục tiêu ứng dụng của bạn.

## Chi tiết nhánh Computer Vision

Nhánh này bắt đầu sau nền tảng chung Giai đoạn 0–3. CV1–CV4 xây trục xử lý ảnh, học đặc trưng, phát hiện và dự đoán theo pixel. CV5–CV7 mở rộng sang hình học 3D, mô hình nền tảng và vận hành trên dữ liệu thực tế. Các bài trong trục cơ sở cung cấp kiến thức dùng chung cho nhiều chuyên đề.

### Cách học và trạng thái tài liệu

- Bản mở rộng gồm **63 bài, 128 buổi**, tương đương khoảng **192–256 giờ**. Nếu học 4–6 buổi mỗi tuần thì dành khoảng **22–32 tuần sau nền tảng chung** để hoàn thành toàn nhánh. Tiến độ dự án thực tế phụ thuộc vào việc thu và gán nhãn dữ liệu.
- CV1–CV4 gồm **38 bài, 74 buổi**. Học theo thứ tự các mã trong mỗi giai đoạn. CV5 có thể học sau CV1.11 nếu đã ôn toán. CV6 dùng kiến thức CV2, CV3 và Attention ở 3.12. CV7 chọn chuyên đề theo đầu ra dự án. Có thể học C.1 và C.6 song song với CV7.5–CV7.7. Dùng kết quả CV7.8 làm nền cho đồ án C.9 nếu tiếp tục triển khai cùng hệ thống.
- **Đã biên soạn đủ 63 bài** gồm [CV1.1–CV1.11](bai_hoc/giai_doan_cv1), [CV2.1–CV2.10](bai_hoc/giai_doan_cv2), [CV3.1–CV3.10](bai_hoc/giai_doan_cv3), [CV4.1–CV4.7](bai_hoc/giai_doan_cv4), [CV5.1–CV5.9](bai_hoc/giai_doan_cv5), [CV6.1–CV6.8](bai_hoc/giai_doan_cv6) và [CV7.1–CV7.8](bai_hoc/giai_doan_cv7). Project CV-1 đến CV-6 là các mốc giữa chặng. [CV7.8 là đồ án tổng hợp](bai_hoc/giai_doan_cv7/bai_cv7.08_do_an_tong_hop_computer_vision.md).
- Chủ đề U-Net trong CV4 cũ nằm ở CV4.1; SAM chuyển thành CV4.4. Vision Transformer và CLIP/VLM chuyển sang CV6.1 và CV6.3–CV6.4. OCR và khuôn mặt nằm ở CV7.1–CV7.2.

| Mục tiêu | Thứ tự học phù hợp |
|---|---|
| Phân loại, phát hiện và theo dõi | CV1 → CV2 → CV3, sau đó CV7.5–CV7.8 nếu cần triển khai |
| Đo vùng vật thể theo pixel | CV1 → CV2 → CV3.1–CV3.2 → CV4 |
| Đo kích thước thật và dựng cảnh 3D | CV1, nhất là CV1.5 và CV1.10–CV1.11 → CV5 |
| Tìm ảnh và hỏi đáp bằng văn bản | CV2 + 3.12 + CV3.1 → CV6; học thêm đánh giá detection hoặc CV4 khi đầu ra cần hộp hoặc mặt nạ |
| Học toàn bộ chương trình | CV1 → CV2 → CV3 → CV4 → CV5 → CV6 → CV7 |

### CV1

**Xử lý ảnh số và đặc trưng cổ điển · 20 buổi**

Kiến thức tiên quyết gồm Nền tảng chung 1.3, 1.5 và 1.8. Tách vật bằng quy tắc ảnh, ghép điểm và kiểm tra một phép biến đổi.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV1.1 | Pixel, RGB/BGR/HSV và ảnh xám | 1 | Đọc shape và tách màu bằng mặt nạ. |
| CV1.2 | Filtering và thresholding | 2 | So Gaussian, median, Otsu và ngưỡng cục bộ trên ảnh sáng không đều. |
| CV1.3 | Cạnh và đường bao | 2 | Đo gradient, chạy Canny và kiểm tra hộp từ contour. |
| CV1.4 | Hình thái học và histogram | 2 | Chọn kernel mở/đóng và đo ảnh hưởng của cân bằng tương phản. |
| CV1.5 | Biến đổi hình học 2D | 1 | Đổi kích thước, xoay và chỉnh phối cảnh, giữ ảnh khớp với nhãn. |
| CV1.6 | Video và camera | 1 | Đọc, ghi, mở lại video và phân biệt FPS nguồn với thông lượng. |
| CV1.7 | Project CV-1 · Đếm vật bằng OpenCV | 3 | Đo lỗi đếm trên các cảnh giữ riêng và xem hộp bỏ sót hoặc báo nhầm. |
| CV1.8 | Quá trình tạo ảnh và lấy mẫu | 2 | Giải thích ánh sáng, phơi sáng, gamma, lượng tử hóa và răng cưa; kiểm tra khử răng cưa khi thu nhỏ. |
| CV1.9 | Miền tần số và phục hồi ảnh | 2 | Đọc Fourier 2D, nối lọc không gian với lọc tần số và đo tác động lên nhiễu, độ nét. |
| CV1.10 | Điểm đặc trưng và bộ mô tả | 2 | So Harris, SIFT và ORB qua ảnh thay đổi góc, ánh sáng hoặc tỉ lệ. |
| CV1.11 | Ghép điểm, RANSAC và homography | 2 | Ghép ảnh có chồng lấn; báo tỉ lệ inlier (điểm khớp phù hợp mô hình) và kiểm tra khi cảnh có thị sai. |

### CV2

**Học đặc trưng và phân loại ảnh · 19 buổi**

Kiến thức tiên quyết gồm CV1.1–CV1.5 và các bài PyTorch 3.5–3.10. Xây mô hình phân loại, đối chứng thay đổi và đọc lỗi theo lớp.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV2.1 | Tích chập và pooling | 2 | Tự tính một kernel, kiểm tra shape, tham số và vùng cảm nhận. |
| CV2.2 | LeNet và VGG | 1 | Đọc kích thước qua các tầng và chạy một bước huấn luyện. |
| CV2.3 | ResNet và EfficientNet | 2 | Giải thích đường tắt, MBConv và đánh đổi độ phân giải với chi phí. |
| CV2.4 | Tăng cường dữ liệu | 1 | Chọn phép biến đổi giữ nhãn và tách biến đổi train với validation. |
| CV2.5 | Transfer learning và fine-tuning | 2 | So đóng băng thân với mở một tầng, kiểm tra BatchNorm và optimizer. |
| CV2.6 | Project CV-2 · Phân loại chữ số bằng CNN | 3 | So baseline với tăng cường dữ liệu, chấm test và nạp lại mô hình. |
| CV2.7 | Thiết kế đầu ra và hàm mất mát | 2 | Phân biệt multi-class với multi-label; kiểm tra logits, softmax, sigmoid và trọng số lớp. |
| CV2.8 | Dữ liệu ảnh và thiết kế thí nghiệm | 2 | Chia theo nguồn, kiểm tra ảnh trùng hoặc nhãn sai và lập đối chứng cùng ngân sách. |
| CV2.9 | Đánh giá theo lớp và độ tin cậy | 2 | Báo macro-F1, vẽ biểu đồ hiệu chuẩn xác suất và kiểm tra theo nhóm ảnh khó. |
| CV2.10 | Thực nghiệm phân loại ảnh màu | 2 | So CNN nhỏ và transfer learning trên cùng split; báo hiệu năng, kích thước và chi phí suy luận. |

### CV3

**Phát hiện và theo dõi đối tượng · 20 buổi**

Kiến thức tiên quyết gồm CV1.6, CV2.1–CV2.6 và đánh giá phân loại ở 2.5. Khoanh vật theo lớp, liên kết qua video và định lượng lỗi ở cả hai bước.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV3.1 | Phân loại, phát hiện, phân đoạn và IoU | 1 | Đổi định dạng hộp và tính độ chồng lấn. |
| CV3.2 | NMS, precision, recall và mAP | 2 | Tự lọc trùng, ghép nhãn theo thứ hạng và đọc AP theo ngưỡng IoU. |
| CV3.3 | YOLO | 2 | Chạy suy luận trên ảnh, kiểm tra letterbox và thử ngưỡng giữ hộp. |
| CV3.4 | Gắn nhãn và huấn luyện YOLO | 2 | Tạo bộ ảnh có nhãn YOLO, chia theo nguồn và chấm model trên test. |
| CV3.5 | Suy luận video và theo dõi | 2 | Thử ghép tâm và ByteTrack, kiểm tra mất bám và đổi ID. |
| CV3.6 | Project CV-3 · Theo dõi và đếm qua vạch | 3 | Xuất video có ID, lưu thời điểm qua vạch và báo sai số theo clip. |
| CV3.7 | Họ kiến trúc detector | 2 | So Faster R-CNN, RetinaNet, YOLO và DETR qua cơ chế sinh và chọn dự đoán. |
| CV3.8 | Gán mục tiêu và hàm mất mát detection | 2 | So cách gán mẫu theo anchor và anchor-free; thử focal loss, hồi quy hộp và đánh giá vật nhỏ. |
| CV3.9 | Theo dõi nhiều đối tượng nâng cao | 2 | Thử dự đoán Kalman, ghép Hungarian và đọc IDF1, HOTA cùng số lần đổi ID. |
| CV3.10 | Đánh giá detector và tracker trên dữ liệu thật | 2 | Lập bảng lỗi theo vật nhỏ, che khuất, ánh sáng và từng nguồn camera. |

### CV4

**Phân đoạn và dự đoán theo pixel · 15 buổi**

Kiến thức tiên quyết gồm CV2.1, CV2.5 và CV3.1–CV3.2; ôn contour ở CV1.3. Tạo mặt nạ, định lượng chất lượng theo pixel và chọn phương pháp phân đoạn phù hợp.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV4.1 | Semantic segmentation với U-Net | 2 | Tạo tensor logits theo pixel, theo dõi encoder–decoder và đường nối tắt. |
| CV4.2 | Nhãn mặt nạ và đánh giá phân đoạn | 2 | Giữ ID khi đổi kích thước; tính Dice, mIoU, xử lý nhãn bỏ qua và lớp hiếm. |
| CV4.3 | Instance segmentation và panoptic segmentation | 2 | Đọc Mask R-CNN, phân biệt vật thể đếm được với vùng nền và đọc mask AP, PQ. |
| CV4.4 | Phân đoạn theo lời nhắc với SAM | 2 | Tạo mask từ điểm hoặc hộp, đánh giá độ nhạy với lời nhắc và lỗi khi đổi miền ảnh. |
| CV4.5 | Điểm mốc và ước lượng tư thế | 2 | So tọa độ trực tiếp với bản đồ nhiệt, xử lý điểm bị che và đọc PCK hoặc OKS. |
| CV4.6 | Ứng dụng mặt nạ vào phép đo hình dạng | 2 | Tách vật dính nhau, đo diện tích theo pixel và kiểm tra độ nhạy với sai số biên. |
| CV4.7 | Project CV-4 · Phân đoạn để đo vùng vật thể | 3 | So baseline ngưỡng ảnh với một mô hình phân đoạn; báo Dice, IoU và sai số diện tích. |

### CV5

**Hình học camera và thị giác 3D · 19 buổi**

Kiến thức tiên quyết gồm CV1.5, CV1.10–CV1.11; ôn đại số tuyến tính 1.8, bổ sung bình phương tối thiểu và SVD khi ước lượng mô hình. Hiệu chuẩn camera, ước lượng tư thế và tái tạo hình học từ nhiều ảnh.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV5.1 | Mô hình camera và hệ tọa độ | 2 | Tính phép chiếu pinhole từ điểm 3D tới pixel, đọc nội tham số và ngoại tham số. |
| CV5.2 | Hiệu chuẩn và khử méo ống kính | 2 | Dùng bàn cờ, kiểm tra sai số chiếu lại theo ảnh và vùng ảnh. |
| CV5.3 | Đo trên mặt phẳng và ước lượng tư thế | 2 | Dùng homography cho mặt phẳng và PnP cho 3D–2D; kiểm tra đơn vị đo. |
| CV5.4 | Hình học hai góc nhìn | 2 | Giải thích đường epipolar, ma trận Fundamental và Essential; lọc cặp điểm sai. |
| CV5.5 | Stereo và độ sâu | 2 | Chỉnh cặp ảnh, đo disparity, tam giác hóa và kiểm tra vùng không có khớp. |
| CV5.6 | Structure from Motion và Bundle Adjustment | 2 | Tái tạo thưa từ nhiều ảnh, giải thích bất định tỉ lệ và giảm lỗi chiếu lại. |
| CV5.7 | Chuyển động camera và Visual SLAM | 2 | Tách Visual Odometry khỏi bài toán lập bản đồ, kiểm tra drift và vòng lặp. |
| CV5.8 | Đám mây điểm và biểu diễn cảnh | 2 | Dựng điểm từ RGB-D, thử đăng ký điểm và so mesh, voxel, NeRF, Gaussian Splatting ở mức khái niệm. |
| CV5.9 | Project CV-5 · Đo bằng camera hoặc dựng 3D | 3 | Hiệu chuẩn rồi đối chiếu kích thước vật chuẩn, hoặc dựng điểm 3D và báo độ khớp. |

### CV6

**Mô hình nền tảng, hiểu video và sinh ảnh · 17 buổi**

Kiến thức tiên quyết gồm CV2, tổng quan Attention 3.12 và CV3.1; học CV4.1 trước bài CV6.4. Dùng biểu diễn ảnh đã học, kết nối ảnh với văn bản và kiểm tra chất lượng theo tác vụ.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV6.1 | Vision Transformer | 2 | Tách patch, mã vị trí, self-attention và đọc chi phí thay đổi theo số patch. |
| CV6.2 | Học tự giám sát cho ảnh | 2 | So học đối sánh biểu diễn với tái tạo patch bị che, thử encoder cố định trên dữ liệu đích. |
| CV6.3 | CLIP và nhận dạng theo văn bản | 2 | Dùng embedding ảnh–chữ để tìm ảnh và phân loại zero-shot; thử độ nhạy với prompt. |
| CV6.4 | Mô hình thị giác–ngôn ngữ và grounding | 2 | Thử hỏi đáp ảnh, nối mô tả với vùng ảnh hoặc mặt nạ; chấm lỗi đếm, suy diễn và định vị. |
| CV6.5 | Nhận dạng hành động và hiểu video | 2 | So lấy mẫu frame, optical flow, CNN 3D và attention theo thời gian. |
| CV6.6 | Sinh và chỉnh sửa ảnh bằng diffusion | 2 | Giải thích quá trình thêm nhiễu, khử nhiễu và điều kiện hóa; phân tích độ tin cậy của ảnh sinh. |
| CV6.7 | Thích nghi mô hình với miền đích | 2 | So few-shot, tinh chỉnh nhẹ và kiểm tra chuyển miền trên nhóm ảnh chưa thấy. |
| CV6.8 | Project CV-6 · Tìm ảnh bằng mô tả | 3 | So truy vấn bằng từ khóa với embedding ảnh–chữ, báo Recall@K và phân tích truy vấn khó. |

### CV7

**Chuyên đề ứng dụng và triển khai Computer Vision · 18 buổi**

Kiến thức tiên quyết gồm CV1–CV4 cho các bài triển khai; dùng CV5 hoặc CV6 khi đề tài cần. Đo chất lượng trên dữ liệu thật và vận hành được hệ thống trong điều kiện sử dụng.

| Mã bài | Chủ đề | Buổi | Đầu ra kiểm tra |
|---|---|---|---|
| CV7.1 | OCR và đọc biển số | 2 | Nối phát hiện vùng chữ, chỉnh phối cảnh, đọc chuỗi và chấm CER hoặc độ đúng cả biển. |
| CV7.2 | Xác minh và nhận diện khuôn mặt | 2 | Phân biệt xác minh 1:1 và nhận diện 1:N; học embedding, FAR/FRR và kiểm tra trên dữ liệu có sự đồng ý. |
| CV7.3 | Phát hiện bất thường trong ảnh | 2 | So phân loại lỗi có nhãn với học từ ảnh bình thường, đo báo nhầm theo ảnh và vị trí. |
| CV7.4 | Ứng dụng nhiều loại ảnh | 2 | Chọn một miền như ảnh vệ tinh, ảnh y sinh hoặc kiểm định công nghiệp; phân tích độ phân giải, nguồn nhãn và sai lệch dữ liệu. |
| CV7.5 | Đóng gói mô hình và kiểm tra tương đương | 2 | Áp dụng phần C vào mô hình CV; kiểm tra tiền xử lý, tọa độ hộp và kết quả trước/sau xuất. |
| CV7.6 | Đo độ trễ và xử lý video thực tế | 2 | Đo p50/p95, thông lượng, bộ nhớ và tỉ lệ rơi frame trên thiết bị đích. |
| CV7.7 | Theo dõi lỗi sau triển khai | 2 | Thiết kế ghi lỗi, kiểm tra dịch chuyển dữ liệu, phân tích lỗi theo nhóm và quy trình cập nhật model. |
| CV7.8 | Đồ án tổng hợp Computer Vision | 4 | Nộp dữ liệu hoặc tài liệu nguồn, split, baseline, kết quả test độc lập, demo và giới hạn vận hành. |

### Mốc hoàn thành

Hoàn thành đồ án CV7.8 trên dữ liệu ngoài bài mẫu. Chọn thước đo theo đầu ra, chẳng hạn mask IoU cho phân đoạn, sai số mm cho phép đo hoặc lỗi theo clip cho theo dõi. Dùng tập test giữ riêng từ trước, so với ít nhất một baseline, rồi phân tích ca sai cùng giới hạn của hệ thống. Nếu triển khai, đo thêm độ trễ trên thiết bị đích và kiểm tra tiền xử lý sau khi xuất mô hình.

Các mảng có thể đào sâu tùy bài toán gồm nhiếp ảnh tính toán, xử lý ảnh y sinh, viễn thám, thị giác robot và học đa phương thức. Dùng các mốc ở trên để xác định phần nền tảng có thể tái sử dụng và phần cần học thêm.

### Tài liệu đối chiếu

- Đối chiếu phạm vi thị giác cổ điển, phân tích video và hình học với [CMU 16-385 Computer Vision](https://www.cs.cmu.edu/~16385/) và [Computer Vision: Algorithms and Applications của Richard Szeliski](https://szeliski.org/Book/).
- Đối chiếu phần học sâu với [Stanford CS231n](https://cs231n.stanford.edu/).
- Tra mô hình camera, hiệu chuẩn và thuật toán tái tạo ở [OpenCV calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).

## Tổng số bài

| Phần | Số bài |
|---|---|
| A. Nền tảng chung (GĐ 0–3) | 46 |
| B. Nhánh CV (CV1–CV7) | 63 (38 bài trong CV1–CV4) |
| B. Nhánh NLP (NLP1–NLP4) | 24 |
| C. Triển khai | 9 |
