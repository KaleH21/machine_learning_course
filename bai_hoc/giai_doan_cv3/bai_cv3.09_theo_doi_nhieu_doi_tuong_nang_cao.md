# Bài CV3.9 – Theo dõi nhiều đối tượng nâng cao

> **CV3 · 2 buổi** · Buổi 1 dự đoán chuyển động và ghép cặp. Buổi 2 đo chất lượng giữ ID.

## Mục tiêu bài học

Sau bài này bạn có thể:

- Dự đoán vị trí bằng mô hình vận tốc không đổi và cập nhật Kalman khi có phép đo.
- Dùng bộ giải bài toán gán để tìm cách ghép nhiều track với nhiều phát hiện.
- Phân biệt số lần đổi ID, IDF1 và HOTA qua một clip ngắn.
- Kiểm tra tác động của việc mất phát hiện đối với track và báo cáo chỉ số theo cả clip.

## Ôn nhanh kiến thức cần có

CV3.5 dùng tâm hộp, frame, ID và ByteTrack. CV3.6 cần ID nhất quán để đếm qua vạch. CV3.7 minh họa vì sao ghép tối ưu tổng có thể khác chọn từng ô.

## Mở đầu

Xem bốn frame có một người đi sau một cột. Detector khoanh đúng người ở cả các frame bạn đem chấm nhưng tracker đổi số áo từ ID 10 sang ID 11 sau khi người đó hiện lại. Nếu người này đi qua vạch lúc ID đổi, chương trình có thể đếm hai lượt. Một bảng chỉ ghi số hộp đúng sẽ chưa chỉ được nguyên nhân.

## Trực giác

Khi người đi sau cột, bạn tiếp tục nhìn về phía họ đang bước tới. Khi thấy lại, bạn sửa dự đoán một phần theo vị trí vừa thấy. Nếu có hai người xuất hiện gần nhau, hãy đặt hai khả năng cạnh nhau và chọn cách phân vai tốt nhất cho cả hai. Cuối video, đọc cả đường đi để xem mỗi người được giữ cùng tên bao lâu.

## Lý thuyết chi tiết

### Thuật ngữ

| Tên tiếng Anh | Nghĩa tiếng Việt | Giải thích | Ví dụ |
|---|---|---|---|
| Multiple-object tracking (MOT) | Theo dõi nhiều đối tượng | Gán ID để nối các phát hiện của cùng một vật qua thời gian. | Giữ hai ID riêng cho hai người đi qua cổng. |
| State | Trạng thái | Tập giá trị mô tả vị trí hoặc chuyển động hiện tại của track. | Tâm ở 10 pixel và vận tốc 2 pixel/frame. |
| Kalman filter | Bộ lọc Kalman | Dự đoán trạng thái và cập nhật dựa vào phép đo cùng độ bất định. | Dự đoán tâm ở 12, quan sát thấy ở 13. |
| Gating | Chặn cặp theo điều kiện | Loại cặp không hợp lệ trước khi chấp nhận ghép. | Bỏ ứng viên quá xa vị trí dự đoán. |
| Hungarian algorithm | Thuật toán Hungarian | Một cách giải bài toán gán một đối một tối ưu tổng chi phí. | Ghép hai track với hai hộp sao cho tổng khoảng cách thấp. |
| ID switch (IDSW) | Lần đổi định danh | Một vật chuẩn đang được gắn với một ID dự đoán rồi bị gắn ID khác theo quy tắc chấm. | Người A đổi từ ID 10 sang 11. |
| IDF1 | Điểm F1 định danh | Kết hợp precision và recall định danh sau ghép ID toàn chuỗi. | Hai ID dự đoán chia đôi một đường đi làm IDF1 giảm. |
| HOTA | Độ chính xác theo dõi bậc cao | Cân bằng độ chính xác phát hiện và liên kết ở nhiều ngưỡng khớp. | Cùng số hộp đúng nhưng liên kết rời rạc cho HOTA thấp hơn. |

### Dự đoán, ghép và cập nhật

Với mô hình một chiều, $x$ là vị trí tính bằng pixel, $v$ là vận tốc tính bằng pixel/frame và $\Delta t$ là số frame từ lần cập nhật trước. Dự đoán vị trí là $x_{pred}=x+v\Delta t$. Chẳng hạn $x=10$, $v=2$, $\Delta t=1$ cho $x_{pred}=12$ pixel. Nếu đo được $z=13$ pixel và hệ số cập nhật vị trí $K_x=0{,}75$ thì $x_{new}=x_{pred}+K_x(z-x_{pred})=12{,}75$ pixel. $K_x$ không có đơn vị và được tính từ độ bất định của dự đoán và phép đo. Vận tốc cũng có thể thay đổi sau cập nhật. Khi mất phép đo, chỉ chạy bước dự đoán và cập nhật độ bất định.

Bộ lọc bên dưới dùng trạng thái `[x, v]`, ma trận chuyển trạng thái `F` có kích thước `(2, 2)`, `H` kích thước `(1, 2)` để đo vị trí, và `P` kích thước `(2, 2)` lưu hiệp phương sai. Hai đường chéo của `P` có đơn vị pixel vuông và bình phương pixel/frame. `Q` là hiệp phương sai nhiễu chuyển động. `R` là phương sai phép đo, tính bằng pixel vuông. Ví dụ đặt `Q` bằng 0 để dễ tính tay, với `P` đầu có phương sai vị trí 2, vận tốc 1, và `R` bằng 1. Sau một bước dự đoán, phương sai vị trí là $2+1=3$, nên $K_x=3/(3+1)=0{,}75$.

Ghép track với phát hiện bằng ma trận chi phí. Mỗi hàng là một track dự đoán, mỗi cột là một phát hiện. Có thể dùng khoảng cách tâm theo pixel hoặc một trừ IoU, tùy cấu hình. Với ma trận `[[1, 3], [2, 6]]`, chọn ô 1 trước cho tổng $1+6=7$. Ghép chéo cho tổng $3+2=5$. Nếu chặn cặp quá xa, track hoặc hộp còn dư có thể đi tiếp theo quy tắc riêng, chẳng hạn giữ track mất tối đa một số frame rồi kết thúc. SORT kết hợp Kalman và bài toán gán; ví dụ dưới dùng một chiều và khoảng cách tâm để dễ kiểm. [Bài báo SORT](https://arxiv.org/abs/1602.00763)

```text
Track cũ → dự đoán → chặn và ghép ← phát hiện mới
                           ↓
     cập nhật track khớp / giữ track mất tạm / mở track mới
```

### Ba cách đọc lỗi định danh

Giả sử một vật chuẩn `A` có mặt ở cả bốn frame, hộp dự đoán luôn trùng hộp chuẩn, và ID dự đoán lần lượt là `10, 10, 11, 11`.

- **IDSW.** ID dự đoán thay một lần giữa frame 2 và 3. Với khoảng trống hoặc nhiều vật, dùng quy tắc ghép theo thời gian của bộ đánh giá.
- **IDF1.** Ghép toàn chuỗi một ID chuẩn với tối đa một ID dự đoán. ID 10 hoặc 11 đều cho hai hộp đúng định danh `IDTP`. Hai hộp còn lại vừa là `IDFP` (báo sai định danh), vừa để trống hai `IDFN` (thiếu định danh đúng). Chỉ số không có đơn vị, $IDF1=2IDTP/(2IDTP+IDFP+IDFN)=4/8=0{,}5$. Trong trường hợp chung, bộ đánh giá tìm ghép ID toàn chuỗi theo số lần đồng xuất hiện có IoU hợp lệ. [Bài báo IDF1](https://arxiv.org/abs/1609.01775)
- **HOTA.** Ở một ngưỡng IoU $\alpha$, $DetA=TP/(TP+FP+FN)$ đo phát hiện. $AssA$ là trung bình độ khớp liên kết qua các phát hiện đã ghép. Với một cặp ID, độ khớp lấy số lần cặp đi cùng chia cho số lần xuất hiện của ít nhất một trong hai ID, theo các ghép tại ngưỡng đó. Ở đây $DetA=4/4=1$ và mỗi cặp có độ khớp $2/4=0{,}5$, nên $HOTA_\alpha=\sqrt{DetA\cdot AssA}=\sqrt{0{,}5}\approx0{,}707$. Các hộp đều trùng khít nên kết quả ví dụ như nhau mọi ngưỡng chuẩn. HOTA chuẩn lấy trung bình trên các ngưỡng 0,05 đến 0,95, bước 0,05 và có quy tắc ghép riêng. [Bài báo HOTA](https://arxiv.org/abs/2009.07736) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## Thực hành Colab

Chạy các ô tuần tự trong runtime Python của Colab có NumPy. Dữ liệu cố định. Đo ở một chiều rồi đọc các điểm định danh qua ví dụ bốn frame.

### Ô 1 – Cập nhật Kalman khi có phép đo

Đầu vào là trạng thái lúc đầu và phép đo ở bước kế tiếp. Mã biểu diễn hàng `H` bằng mảng một chiều `observe` có shape `(2,)` để phép đo vị trí trả một số. Đầu ra gồm vị trí, vận tốc và phương sai mới.

```python
import numpy as np

state = np.array([10.0, 2.0])
cov = np.diag([2.0, 1.0])
transition = np.array([[1., 1.], [0., 1.]])
observe = np.array([1., 0.])
process_cov = np.zeros((2, 2))
measure_var = 1.0

# Dự đoán trước khi nhìn phép đo.
predicted = transition @ state
pred_cov = transition @ cov @ transition.T + process_cov
print('Dự đoán:', predicted.tolist())

measurement = 13.0
innovation = measurement - observe @ predicted
gain = pred_cov @ observe / (observe @ pred_cov @ observe + measure_var)
updated = predicted + gain * innovation
updated_cov = pred_cov - np.outer(gain, observe @ pred_cov)
print('Hệ số:', gain.tolist())
print('Cập nhật:', updated.tolist(), 'phương sai x:', updated_cov[0, 0])
```

```text
Dự đoán: [12.0, 2.0]
Hệ số: [0.75, 0.25]
Cập nhật: [12.75, 2.25] phương sai x: 0.75
```

### Ô 2 – Ghép toàn bảng và chặn cặp xa

Sau Ô 1. Dùng bảng chi phí giả lập `(2, 2)`. Thử bước rút gọn hàng và cột của Hungarian. Trừ một hằng số ở mỗi hàng hay cột giữ thứ tự chi phí của các cách ghép đầy đủ. Trên bảng 2 × 2, sau rút gọn sẽ có một cách ghép toàn ô 0. Bảng lớn có thể cần thêm các bước để tạo một cách ghép toàn ô 0. Khi dùng số track thay đổi, `scipy.optimize.linear_sum_assignment` giải cùng bài toán gán trên bảng chữ nhật bằng thuật toán Jonker–Volgenant cải biên. [Tài liệu SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

```python
def assign(cost, max_cost):
    # Với hai hàng và chi phí không âm, giữ nhiều cặp hợp lệ trước.
    penalty = 3 * (max_cost + 1)
    table = [[value if value <= max_cost else penalty for value in row]
             for row in cost]
    reduced = [[value - min(row) for value in row] for row in table]
    for col in range(2):
        offset = min(reduced[0][col], reduced[1][col])
        for row in reduced:
            row[col] -= offset
    # Mỗi hàng và mỗi cột dùng đúng một lần trong phép ghép đầy đủ.
    cols = (0, 1) if reduced[0][0] == reduced[1][1] == 0 else (1, 0)
    return [(i, j) for i, j in enumerate(cols) if cost[i][j] <= max_cost]


cost = [[1, 3], [2, 6]]
for limit in (6, 2):
    pairs = assign(cost, limit)
    print(limit, pairs, sum(cost[i][j] for i, j in pairs))
```

```text
6 [(0, 1), (1, 0)] 5
2 [(0, 0)] 1
```

### Ô 3 – So hai chuỗi ID có cùng số hộp đúng

Sau Ô 2. Chỉ dùng một vật chuẩn có mặt mọi frame, một hộp dự đoán khớp hoàn hảo mỗi frame. Các công thức dưới rút gọn theo đúng các giả thiết này. Khi có nhiều vật, FP, FN hoặc các ghép không rõ, dùng TrackEval cho chỉ số chuẩn.

```python
from collections import Counter
from math import sqrt

for ids in ([10, 10, 10, 10], [10, 10, 11, 11]):
    count = Counter(ids)
    total = len(ids)
    switches = sum(a != b for a, b in zip(ids, ids[1:]))
    idtp = max(count.values())
    idfp = idfn = total - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn)
    # Mỗi phát hiện khớp được tính một lần vào trung bình AssA.
    assa = sum((count[identity] / total) for identity in ids) / total
    hota = sqrt(1.0 * assa)
    print(ids, switches, round(idf1, 3), round(hota, 3))
```

```text
[10, 10, 10, 10] 0 1.0 1.0
[10, 10, 11, 11] 1 0.5 0.707
```

## Lỗi thường gặp

| Dấu hiệu | Kiểm tra và sửa |
|---|---|
| Tăng vận tốc khi đổi FPS hoặc bỏ frame | Chuyển đơn vị nhất quán hoặc cập nhật đúng số frame trôi qua. |
| Tracker nhảy xa sang hộp không liên quan | Đặt chặn cặp và giữ trạng thái chưa ghép cho các track còn sống. |
| IDF1 cao vì chấm lại từ đầu mỗi đoạn ngắn | Chấm toàn clip với đúng phạm vi ID và giữ khung không có phát hiện. |
| HOTA tổng giảm mà chưa rõ nguyên nhân | Đọc DetA, AssA và ca lỗi theo frame ở cùng cấu hình chấm. |

## Ứng dụng trong thực tế

- Giữ ID xe qua một đoạn đường khuất ngắn để đo thời gian qua giao lộ.
- Theo dõi vận động viên trong trận đấu và kiểm tra ID khi hai người giao nhau.
- Theo dõi kiện hàng trên băng chuyền để đối chiếu lần quét mã trước và sau vùng che.

## Tóm tắt

- Kalman dự đoán trước, cập nhật khi có phép đo và lưu độ bất định.
- Ghép tối ưu xử lý cả bảng chi phí. Chặn cặp cho phép có ứng viên không ghép.
- IDSW đếm thay đổi, IDF1 chấm định danh toàn chuỗi, HOTA xét phát hiện cùng liên kết.

```text
Chuyển động → ghép cặp → giữ ID → IDSW / IDF1 / HOTA
```

## Trắc nghiệm

### Nhớ và hiểu

1. Kalman làm gì trước khi đọc phép đo mới? A. Dự đoán. B. Đổi lớp. C. Tính AP. D. Chia tập.
2. Hàng trong ma trận Ô 2 biểu diễn gì? A. Lớp. B. Frame. C. Track. D. File video.
3. IDF1 cần ghép ID trên phạm vi nào? A. Một hộp. B. Một tập neo. C. Một pixel. D. Toàn chuỗi.
4. Hai thành phần trong $HOTA_\alpha$ là gì? A. FPS và AP. B. DetA và AssA. C. IDSW và thời gian. D. Hai ngưỡng confidence.

### Vận dụng

5. Tâm tại 10 pixel, vận tốc 2 pixel/frame. Sau hai bước theo vận tốc không đổi, vị trí dự đoán là bao nhiêu? A. 10. B. 12. C. 14. D. 20.
6. Trong Ô 2, với ngưỡng 2, cột nào còn được ghép? A. Cột 0. B. Cột 1. C. Cả hai. D. Không cột nào.
7. Chuỗi `[10, 11, 10, 11]` có bao nhiêu lần đổi trong Ô 3? A. 0. B. 1. C. 2. D. 3.
8. Nếu `DetA=0.64` và `AssA=0.25`, $HOTA_\alpha$ bằng bao nhiêu? A. 0,16. B. 0,40. C. 0,89. D. 0,64.

### Phân tích

9. So `[10, 10, 11, 11]` với `[10, 11, 10, 11]` theo Ô 3. Đại lượng nào đổi? A. Số hộp đúng. B. IDF1. C. IDSW. D. HOTA.
10. Khi detector mất phép đo ở một frame giữa clip, xử lý nào phù hợp với track đang sống? A. Tạo phép đo vị trí bằng 0. B. Coi box cũ là nhãn. C. Đổi ID ngay. D. Dự đoán và cập nhật độ bất định.

## Thực hành

### Bài 1 – Cơ bản

Giữ cấu hình Ô 1 và thử `measure_var = 9.0`. Chạy lại từ trạng thái ban đầu. So hệ số vị trí và vị trí cập nhật với lần đầu.

```python
measure_var = 9.0
# TODO: tính lại gain từ pred_cov ở Ô 1, rồi in vị trí mới.
```

### Bài 2 – Trung bình

Giải nén `MOT17Labels.zip` vào `MOT17Labels/`. Trong `gt/gt.txt` của `MOT17-02-FRCNN`, tìm một ID lớp 1 có cờ giữ 1 trong ba frame liên tiếp và tâm x thay đổi. Dùng hai tâm đầu để ước lượng vận tốc rồi dự đoán tâm thứ ba. Báo sai số tuyệt đối tính theo pixel. Gợi ý sắp frame theo ID và dùng `left + width / 2`. [Gói nhãn MOT17](https://motchallenge.net/data/MOT17/)

```python
import csv
from collections import defaultdict
from pathlib import Path

root = Path('MOT17Labels')
path = root / 'train/MOT17-02-FRCNN/gt/gt.txt'
centers_by_id = defaultdict(dict)
with path.open() as file:
    for row in csv.reader(file):
        # TODO: lọc theo cờ và lớp rồi lưu tâm x.
        pass
# TODO: tìm một bộ ba frame hợp lệ và tính sai số.
```

### Bài 3 – Thử thách

Tạo một clip số liệu có hai track giao nhau và một frame mất phát hiện. So hai chính sách ghép sử dụng tâm cuối và tâm dự đoán. Tự chấm bằng bảng ID theo frame, số lần đổi và mô tả vị trí tracker bắt đầu phân kỳ.

```python
frames = []
# TODO: điền phát hiện và đối chiếu hai chính sách qua từng frame.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Kalman làm gì khi mất phép đo? | Dự đoán trạng thái và cập nhật độ bất định. |
| Chặn cặp có ích gì? | Không ép track ghép với phát hiện không hợp lệ. |
| IDSW đếm gì? | Số lần định danh gán cho vật chuẩn thay đổi. |
| IDF1 ghép ở phạm vi nào? | Toàn chuỗi. |
| HOTA xem hai mặt nào cùng lúc? | Phát hiện và liên kết. |

## Đọc thêm

CV3.10 dùng các khái niệm chấm detector và theo dõi để xác định nhóm tình huống nào gây lỗi trên dữ liệu thật.

## 🔒 Đáp án và lời giải

1. **A.** Dự đoán là bước đầu. B, C và D thuộc phân lớp, đánh giá và chuẩn bị dữ liệu.
2. **C.** Mỗi hàng là một track. A và B không lập chỉ số của ma trận này. D là nguồn dữ liệu.
3. **D.** Ghép trong cả chuỗi. A quá hẹp, B là ứng viên detector và C là đơn vị ảnh.
4. **B.** Căn bậc hai của tích DetA và AssA. A, C và D gồm các thành phần ngoài định nghĩa.
5. **C.** $10+2\cdot2=14$. A bỏ chuyển động, B chỉ tính một bước, D không theo phép cộng đã cho.
6. **A.** Cột 1 có chi phí nhỏ nhất là 3. B và C dùng cặp bị chặn, D bỏ cặp hợp lệ.
7. **D.** Cả ba lần chuyển frame đều đổi ID. A, B và C đều đếm thiếu.
8. **B.** $\sqrt{0{,}64\cdot0{,}25}=0{,}40$. A mới là tích, C là tổng, D chỉ là DetA.
9. **C.** Một chuỗi có một lần đổi và chuỗi kia có ba lần. A, B, D giữ nguyên vì số hộp và số lần mỗi ID xuất hiện như nhau trong bài toán một vật.
10. **D.** Có thể tiếp tục ước lượng track theo thời gian. A và B thêm phép đo giả, C làm mất định danh khi track còn hợp lệ.

### Lời giải thực hành

- **Bài 1.** `gain[0]` từ 0,75 còn 0,25 vì $3/(3+9)=0{,}25$. Vị trí cập nhật từ 12,75 còn 12,25 pixel.
- **Bài 2.** Gom `float(row[2]) + float(row[4]) / 2` vào từ điển frame của mỗi ID sau khi lọc lớp và cờ. Tìm `t`, `t+1`, `t+2` đều tồn tại. Với ID chuẩn 2 ở frame 1–3, các tâm là 1421,5, 1426,0 và 1431,0 pixel. Dự đoán `1426 + (1426 - 1421.5)` cho 1430,5 pixel, sai 0,5 pixel.
- **Bài 3.** Ví dụ A có tâm `0, 3, 6, 9`, B có tâm `10, 7, mất, 1`. Tới frame 3, A ở 6 gần tâm cuối của B là 7 hơn tâm cuối A là 3, nhưng khớp dự đoán 6 của A. Để B sống qua một lần mất đo, ở frame 4 dự đoán B đến 1. Ghi ID mà hai chính sách thật sự cho ra ở mọi frame, kể cả trường hợp ràng buộc chặn khiến một track được mở mới.
