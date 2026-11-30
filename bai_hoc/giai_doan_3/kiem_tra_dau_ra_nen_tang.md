# Kiểm tra đầu ra – Nền tảng Machine Learning trước khi rẽ nhánh CV/NLP

## Mục tiêu và kiến thức cần ôn

Bài này dùng sau Project 3.13 và tổng hợp Giai đoạn 0–3. Ôn cách đọc shape và làm EDA (1.3–1.12), xây pipeline và đánh giá (2.1–2.19), đọc đường loss và chọn checkpoint (3.5–3.9, 3.13). Làm phần câu hỏi trong khoảng 90 phút. Dành ba buổi cho project, khoảng 2–4 giờ mỗi buổi.

## 1. Trắc nghiệm

Chọn đúng một đáp án mỗi câu.

1. Khu dân cư là đơn vị lấy mẫu. Một hàng bảng giá nhà biểu diễn gì?

    - A. Một căn nhà
    - B. Một khu dân cư
    - C. Một cột giá
    - D. Tất cả các khu

2. CSV thiếu tuổi ở 20% hàng. Điền trung vị trong pipeline, lấy trung vị từ đâu mỗi fold?

    - A. Cả dữ liệu
    - B. Riêng validation
    - C. Riêng train của fold
    - D. Riêng test

3. Ma trận thiết kế có shape `(10, 3)`. `w` có shape `(3,)`. Shape của `A @ w` là gì?

    - A. `(3,)`
    - B. `(10, 3)`
    - C. `(3, 10)`
    - D. `(10,)`

4. Dữ liệu có một giá cực lớn. Số nào thường ít bị giá cực lớn kéo lên hơn?

    - A. Trung vị
    - B. Trung bình
    - C. Phương sai
    - D. Giá trị lớn nhất

5. Bốn lần thử Bernoulli độc lập cho `[1, 1, 0, 1]`. MLE của xác suất ra 1 là bao nhiêu?

    - A. 0,25
    - B. 0,50
    - C. 0,75
    - D. 1

6. Trong BCE, nếu nhãn là 0 và dự đoán xác suất nhãn 1 là 0,2, số hạng loss là gì?

    - A. `-ln(0.2)`
    - B. `-ln(0.8)`
    - C. `ln(0.8)`
    - D. 0,2

7. Mục tiêu của `np.linalg.lstsq(A, y)` trong hồi quy là gì?

    - A. Giảm tổng bình phương phần dư
    - B. Tăng tổng phần dư có dấu
    - C. Tăng số cột
    - D. Giảm tương quan của từng cặp cột

8. Bốn sai số tuyệt đối là 1, 1, 2, 4 nghìn USD. MAE bằng bao nhiêu?

    - A. 1
    - B. 1,5
    - C. 4
    - D. 2

9. So độ bất định của chênh lệch MAE của hai mô hình trên cùng các khu bằng bootstrap. Cần lấy lại gì?

    - A. Các hệ số
    - B. Hai danh sách sai số độc lập
    - C. Các cặp sai số theo cùng ID
    - D. Giá trung bình của train

10. Ma trận nhầm lẫn `[[90, 10], [15, 30]]` có hàng là nhãn thật. Recall lớp 1 là bao nhiêu?

    - A. 30/40
    - B. 30/45
    - C. 90/100
    - D. 30/145

11. Khi chi phí bỏ sót tăng, bạn nên làm gì để chọn ngưỡng?

    - A. Tính lại chi phí ứng viên trên validation
    - B. Quét ngưỡng trên test
    - C. Chọn ngưỡng cao nhất
    - D. Giữ 0,5 bất kể chi phí

12. Vì sao AUC giữ nguyên khi đổi ngưỡng quyết định nhưng giữ nguyên các điểm xác suất?

    - A. Nhãn đổi
    - B. Test lớn hơn
    - C. Số FP bất biến
    - D. Thứ tự điểm giữ nguyên

13. Mô hình cây có train score cao và validation score thấp. Dấu hiệu điển hình là gì?

    - A. Thiếu cột đích
    - B. Quá khớp
    - C. Dưới khớp trên train
    - D. Cân bằng lớp hoàn hảo

14. KNN dùng khoảng cách. Giá trị đặc trưng tính bằng đồng và bằng số năm. Cách thử hợp lệ là gì?

    - A. Fit scaler trên test
    - B. Bỏ mọi cột
    - C. Đặt scaler trước KNN trong pipeline
    - D. Chuẩn hóa cột đích

15. Một lớp hiếm. Mô hình luôn đoán lớp đông. Chỉ số nào trực tiếp phát hiện khả năng bỏ sót lớp hiếm?

    - A. Thời gian fit
    - B. R²
    - C. RMSE
    - D. Recall lớp hiếm

16. Hai cột PCA cùng tính bằng pixel và mục tiêu là giữ hình học theo đơn vị pixel. Tiền xử lý nào phù hợp?

    - A. Chỉ trừ trung bình mỗi cột
    - B. Bắt buộc chia độ lệch chuẩn
    - C. Bỏ cột có phương sai lớn
    - D. Đổi nhãn thành one-hot

17. Nhiều ảnh của một bệnh nhân. Cần đánh giá trên người chưa gặp. Fold nên chia theo gì?

    - A. Từng ảnh ngẫu nhiên
    - B. Nhãn dự đoán
    - C. ID bệnh nhân
    - D. Độ sáng ảnh

18. Dự báo doanh thu tuần tới. Cách chia mô phỏng đúng bài toán là gì?

    - A. Trộn tuần
    - B. Train ở quá khứ, validation ở thời điểm sau
    - C. Train ở tương lai
    - D. Chọn tuần theo doanh thu thật

19. Xếp hạng tương quan với nhãn rồi giữ 10 cột trước khi chia dữ liệu. Vấn đề chính là gì?

    - A. Nhãn test tác động đến danh sách cột
    - B. Có quá ít fold
    - C. Thiếu PCA
    - D. CV cần thêm GPU

20. Một batch đi qua mạng để tạo logits. Đó là bước gì?

    - A. Phân tầng
    - B. Đọc checkpoint
    - C. Backpropagation
    - D. Forward propagation

21. Mục đích của backpropagation là gì?

    - A. Chia test
    - B. Tính gradient của loss theo tham số
    - C. Chọn ID nhóm
    - D. Tính accuracy từ nhãn

22. Với `CrossEntropyLoss` của PyTorch và một nhãn đúng cho mỗi ảnh, truyền gì?

    - A. Logits và ID lớp
    - B. Logits đã làm tròn và ID lớp
    - C. Chỉ xác suất lớn nhất
    - D. Nhãn dự đoán và ID lớp

23. Khi đánh giá mạng có Dropout hoặc BatchNorm trong PyTorch, gọi gì trước vòng lặp?

    - A. `optimizer.step()`
    - B. `model.train()`
    - C. `model.eval()`
    - D. `backward()`

24. Validation loss thấp nhất ở epoch 12, Early Stopping dừng ở epoch 17. Trọng số nào được giữ?

    - A. Epoch 0
    - B. Epoch 5
    - C. Epoch 17
    - D. Epoch 12

25. Kết quả MNIST thấp hơn kỳ vọng. Bạn muốn sửa cấu hình, nên làm gì?

    - A. Thử cấu hình bằng validation, giữ dữ liệu mới cho lần đánh giá cuối tiếp theo
    - B. Tìm cấu hình đứng đầu trên test đã mở
    - C. Bỏ ảnh đoán sai khỏi test
    - D. Thêm ảnh test vào train rồi báo lại cùng điểm

## 2. Tự luận ngắn

1. Hai mô hình giá nhà lệch nhau 1 nghìn USD về MAE. Khoảng bootstrap 95% cho chênh lệch là từ −2 đến 4 nghìn USD. Giải thích khoảng này mang thông tin gì, nó chưa đủ cho kết luận nào và vì sao cần lấy mẫu lại theo cặp.
2. Ba lần gửi thông báo độc lập có nhãn `[1, 0, 1]` và dùng cùng một xác suất mở `p`. Viết likelihood, tìm MLE và giải thích vì sao chia âm log-likelihood cho 3 cho đúng BCE trung bình.
3. Một nhóm làm CV với nhiều ảnh mỗi bệnh nhân. Một nhóm làm NLP với nhiều phiên bản gần giống của cùng tài liệu. Hãy nêu khóa nhóm cho từng tình huống, cách giữ riêng test và cách chọn cấu hình hoặc checkpoint.

## 3. Tìm lỗi rò rỉ trong code

Giả sử `X` là bảng số đã tải xong và `y` là nhãn nhị phân. Đoạn dưới dùng để đọc và phân tích. `SelectKBest` dùng nhãn để xếp hạng từng cột.

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = SelectKBest(f_classif, k=5).fit_transform(X, y)
X = StandardScaler().fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = LogisticRegression().fit(Xtr, ytr)
p = model.predict_proba(Xte)[:, 1]
grid = [0.2, 0.4, 0.6]
best = max(grid, key=lambda t: f1_score(yte, p >= t))
print(best, f1_score(yte, p >= best))
```

Chỉ ra ba lần dữ liệu đánh giá tác động đến quyết định. Vẽ lại luồng từ dữ liệu thô đến báo cáo. Ghi tập nào được truyền vào từng lệnh `fit` và tập nào dùng để chốt ngưỡng.

## 4. Project từ notebook trống – Đọc chữ số trên phiếu kho

### Yêu cầu công việc

Nhóm kiểm kho cần tự điền chữ số từ các ô mã đã cắt và căn giữa. Hãy xây mô hình thử nghiệm để phân loại chữ số 0–9, so với mốc và cho nhóm biết lớp nào thường bị nhầm. Dùng bộ Digits có sẵn trong scikit-learn qua `load_digits()`. Dữ liệu có 1.797 ảnh xám 8 × 8, điểm ảnh 0–16. Mỗi hàng `digits.data` là một ảnh dàn thành 64 số. Dữ liệu này dùng để thử quy trình. Khả năng đọc phiếu kho thật cần được đo trên ảnh thu tại nơi sử dụng. [Tài liệu bộ Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

Bắt đầu bằng một notebook Colab trống. Tự viết các ô tải dữ liệu, chia tập, huấn luyện và báo cáo. Dùng `random_state=42` và phân tầng theo nhãn, giữ 20% làm test rồi lấy 25% của phần còn lại làm validation. Dùng mốc `DummyClassifier(strategy="most_frequent")`. Huấn luyện ít nhất hai cấu hình trong pipeline, chẳng hạn Logistic Regression với hai giá trị `C`. Chốt theo macro F1 trên validation, tức F1 trung bình với trọng số bằng nhau cho mười lớp. Nếu hòa, giữ cấu hình đơn giản hơn theo thứ tự bạn đã ghi trước. Sau khi chốt, dùng test để báo cáo macro F1 và accuracy cho mốc và mô hình đã chọn, kèm ma trận nhầm lẫn và ít nhất hai ảnh đoán sai. Giữ cấu hình và trọng số cố định trong lần báo cáo này.

### Mốc bàn giao

| Buổi | Công việc | Đầu ra |
|---|---|---|
| 1 | Nạp dữ liệu, đọc shape và khóa ID test. Xem ảnh và phân bố nhãn trên train, chốt chỉ số và thứ tự ưu tiên nếu hòa. | Notebook có ô chia tập và bảng kiểm tra ID |
| 2 | Huấn luyện mốc và hai ứng viên. Cất bảng điểm validation, chốt cấu hình. | Bảng so sánh, seed và quyết định có lý do |
| 3 | Mở test, lập báo cáo và chạy lại notebook từ đầu với cấu hình đã chốt. | Notebook, README và báo cáo ngắn |

### Thư mục nộp và README

```text
doc_chu_so/
  doc_chu_so.ipynb
  README.md
  bao_cao.md
  hinh/
    ma_tran_nham_lan.png
```

```markdown
# Đọc chữ số trên phiếu kho

## Bài toán
Đầu vào, đầu ra và giả định về ảnh.

## Chạy lại
Mở notebook trong Colab. Ghi phiên bản thư viện và seed.

## Quy trình
Nguồn, cách giữ riêng test, mốc, ứng viên, thước đo và tiêu chí chọn.

## Kết quả
Bảng validation, điểm test đã chốt, ma trận nhầm lẫn và ví dụ ảnh sai.

## Giới hạn
Đặc điểm ảnh thật cần khảo sát trước khi triển khai.
```

Khi đưa vào portfolio, ghim notebook và README trên GitHub, chèn ma trận nhầm lẫn vào báo cáo và ghi rõ đây là kết quả trên Digits. Bổ sung đường dẫn mở Colab nếu repo được công khai.

### Chấm project trên thang 100

| Tiêu chí | Điểm | Bằng chứng |
|---|---|---|
| Tải và hiểu dữ liệu | 10 | Nguồn, shape, đơn vị pixel và ảnh train |
| Chia tập | 20 | ID rời nhau, seed, phân tầng và test giữ đến cuối |
| Huấn luyện | 20 | Mốc chạy được, hai ứng viên, pipeline fit bằng train |
| Chọn cấu hình | 15 | Bảng macro F1 validation, lý do chọn và quy tắc khi hòa |
| Đánh giá và phân tích lỗi | 25 | Hai chỉ số, ma trận và ít nhất hai ảnh sai kèm diễn giải |
| Bàn giao | 10 | Chạy lại được từ đầu, README và giới hạn rõ ràng |

## 5. Tôi đã sẵn sàng sang giai đoạn tiếp theo chưa?

- [ ] Tôi giải thích được một hàng dữ liệu đại diện cho gì và cột nào là nhãn.
- [ ] Tôi theo dõi được shape từ dữ liệu thô đến đầu ra mô hình.
- [ ] Tôi chia được train, validation và test theo mục tiêu triển khai.
- [ ] Tôi kiểm tra được ID hoặc nhóm giữa các tập có giao nhau hay không.
- [ ] Tôi đưa được tiền xử lý có học tham số vào pipeline.
- [ ] Tôi huấn luyện được một mốc và ít nhất hai ứng viên từ notebook trống.
- [ ] Tôi chốt được ngưỡng, cấu hình hoặc checkpoint bằng validation.
- [ ] Tôi giải thích được BCE từ likelihood và đọc được ma trận nhầm lẫn.
- [ ] Tôi phân biệt dao động của điểm đánh giá với độ bất định của một dự đoán.
- [ ] Tôi chạy lại được notebook và nêu được giới hạn khi đem mô hình sang dữ liệu thật.

## 6. Đáp án và lời giải

### Trắc nghiệm

| Câu | Đáp án | Giải thích |
|---|---|---|
| 1 | B | Một quan sát là một khu. Giá nhà là số tổng hợp theo khu. |
| 2 | C | Bước điền thiếu chỉ học thống kê từ phần train mà mô hình được phép thấy. |
| 3 | D | Nhân mỗi hàng ba cột với ba hệ số cho một số trên mỗi hàng. |
| 4 | A | Trung vị phụ thuộc thứ tự và nằm giữa dãy. |
| 5 | C | Ba lần ra 1 trong bốn lần thử cho `3/4`. |
| 6 | B | Xác suất của nhãn 0 là `1 - 0.2 = 0.8`. |
| 7 | A | Phần dư được bình phương rồi cộng, nên các sai số trái dấu không triệt tiêu. |
| 8 | D | Tổng 8 chia 4 bằng 2 nghìn USD. |
| 9 | C | Lấy cùng ID giữ mối liên hệ giữa hai sai số trên cùng khu. |
| 10 | B | Có 30 TP và 15 FN. Recall lấy 30 chia 45. |
| 11 | A | Chi phí thay đổi nên cần tính lại trên dữ liệu phát triển giữ riêng. |
| 12 | D | ROC-AUC đo thứ tự điểm nên giữ nguyên khi chỉ thay ngưỡng ra quyết định. |
| 13 | B | Mô hình đoán tốt ở train và suy giảm ở mẫu giữ riêng. |
| 14 | C | Khoảng cách nhạy với thang đo. Pipeline giúp fit scaler ở đúng fold. |
| 15 | D | Nếu bỏ sót cả lớp hiếm, recall lớp đó bằng 0. |
| 16 | A | Trừ tâm để chạy PCA và giữ phương sai theo đơn vị pixel. |
| 17 | C | Toàn bộ ảnh của một người phải ở cùng phía trong mỗi fold. |
| 18 | B | Chia theo thời điểm để đo dự báo trên dữ liệu xuất hiện sau train. |
| 19 | A | Xếp hạng trước khi chia đã dùng nhãn của những dòng sẽ vào test. |
| 20 | D | Forward tính đầu ra từ đầu vào và trọng số hiện tại. |
| 21 | B | Gradient cho optimizer biết hướng thay đổi tham số. |
| 22 | A | Hàm loss tự xử lý logits và dùng ID lớp thật để tính loss. |
| 23 | C | Chế độ đánh giá tắt Dropout và dùng thống kê đã lưu của BatchNorm. |
| 24 | D | Khôi phục checkpoint có loss validation tốt nhất. |
| 25 | A | Validation dùng cho vòng sửa. Một tập test mới cho phép đánh giá ứng viên sau sửa. |

### Tự luận

1. Khoảng mô tả mức dao động ước lượng của chênh lệch MAE khi thay đổi mẫu đánh giá. Vì chứa 0, dữ liệu này chưa cho kết luận chắc về mô hình có MAE thấp hơn. Lấy mẫu lại theo ID giữ nguyên việc cả hai mô hình cùng dự đoán một khu.
2. Likelihood của chuỗi quan sát là `p²(1 - p)`. Hai lần ra 1 trong ba lần cho MLE `2/3`. Âm log chuyển tích thành `−2 ln(p) − ln(1 − p)`. Chia 3 lấy trung bình các loss của từng nhãn, tức BCE.
3. Dùng ID bệnh nhân và ID tài liệu gốc hoặc cụm tài liệu gần trùng. Giữ nhóm test riêng, rồi chia phần phát triển sao cho một nhóm chỉ xuất hiện một phía trong mỗi lần chia. Chọn cấu hình hoặc checkpoint trên validation theo thước đo đã chốt. Dùng test cho báo cáo sau cùng.

### Tìm lỗi rò rỉ

1. `SelectKBest` đã dùng nhãn của các dòng sẽ vào test để chọn cột.
2. `StandardScaler` đã dùng giá trị của các dòng sẽ vào test để học trung bình và độ lệch chuẩn.
3. Quét ngưỡng bằng F1 của test rồi báo lại kết quả trên đó đưa nhãn test vào bước chọn ngưỡng.

Chia train, validation, test từ bảng thô. Đặt chọn cột, scaler và Logistic Regression trong một pipeline, rồi gọi `pipeline.fit(Xtr, ytr)`. Tạo xác suất bằng `pipeline.predict_proba(Xval)` và chốt ngưỡng theo F1 của validation. Dùng đúng pipeline và ngưỡng đã chốt trên test. Nếu chọn bằng CV, gọi fit lại toàn bộ pipeline trong từng fold để có dự đoán ngoài fold, như Project 2.19.

### Đối chiếu project sau khi tự làm

Với cách chia trong đề, ba tập có 1.077, 360 và 360 ảnh. Ứng viên ví dụ là `make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))` với `c` lần lượt là 0,1 và 1,0. Gọi `fit` riêng trên train, tính `f1_score(y_val, du_doan_val, average="macro")` cho cả hai, rồi giữ đối tượng đã fit có điểm cao hơn. Lấy `confusion_matrix(y_test, du_doan_test)` với hàng là nhãn thật. Đọc hai ô ngoài đường chéo rồi tìm ảnh test sai tương ứng.

| Mô hình | Macro F1 validation | Macro F1 test | Accuracy test |
|---|---|---|---|
| Mốc lớp đông | 0,019 | 0,018 | 0,100 |
| Logistic Regression, C = 0,1 | 0,970 | | |
| Logistic Regression, C = 1,0 | 0,972 | 0,958 | 0,958 |

Lần chạy mẫu dùng scikit-learn 1.7.2. Mô hình đã chọn nhầm 4 ảnh nhãn 8 thành 1 và 3 ảnh nhãn 1 thành 8. Khi xem ảnh, tìm chi tiết nét viết giúp giải thích các ca sai. Đối chiếu theo rubric và ghi kết quả của lần chạy cùng phiên bản thư viện.
