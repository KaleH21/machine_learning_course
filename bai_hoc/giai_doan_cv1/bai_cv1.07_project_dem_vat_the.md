# Bài CV1.7 – Project CV-1: Phát hiện và đếm vật thể màu bằng OpenCV

> **CV1 · 3 buổi** · Dự án tổng hợp từ dữ liệu, cấu hình đến đánh giá.

## Sau bài này bạn có thể

- Đặc tả đầu vào, đầu ra và giới hạn của một bộ đếm theo màu.
- Xây dựng quy trình HSV → mặt nạ → morphology → đường bao → hộp và số lượng.
- Tách ca hiệu chỉnh khỏi ca đánh giá, đo lỗi đếm và kiểm tra vị trí từng hộp.
- Dùng cùng cấu hình trên một chuỗi khung hình và giải thích giới hạn khi vật chồng hoặc giống màu nền.

## Ôn nhanh

3 buổi. Buổi 1 chốt cấu hình với cảnh hiệu chỉnh. Buổi 2 đo trên cảnh giữ riêng. Buổi 3 chạy theo khung hình và viết báo cáo.

CV1.1 tạo mặt nạ HSV. CV1.3 đo đường bao, CV1.4 làm sạch mặt nạ và CV1.6 đọc từng frame. CV1.5 hữu ích khi cần chuẩn hóa góc chụp.

## Đề bài và trực giác

Một bàn phân loại cần đếm nắp xanh lá. Camera nhìn từ trên xuống. Đầu vào là ảnh BGR hoặc chuỗi frame BGR. Đầu ra cho mỗi frame gồm mặt nạ thô, mặt nạ đã dọn, các hộp nắp và số nắp nhìn thấy. Điều kiện thuận lợi là nắp đặt rời, kích thước tương đối ổn định, nền không có vật xanh lá tương tự và ánh sáng đủ. Các ca ngoài điều kiện này giúp tìm điểm yếu của quy trình.

Hãy xem quy trình như một trạm phân loại. Trạm đầu nhận pixel đúng màu. Trạm sau dọn các đốm nhỏ. Trạm cuối nhìn từng vùng và quyết định có giữ hộp hay không. Khi đếm sai, mở ảnh ở mỗi trạm để biết quyết định sai xuất hiện ở đâu.

## Thiết kế và cách đánh giá

| Thuật ngữ | Nghĩa tiếng Việt | Ví dụ |
|---|---|---|
| Pipeline | Quy trình xử lý | Đổi HSV, lọc màu, dọn mặt nạ rồi đo đường bao. |
| Calibration set | Tập hiệu chỉnh | Cảnh mẫu dùng để quyết định khoảng HSV và diện tích chấp nhận. |
| Ground truth | Nhãn chuẩn | Số nắp và tọa độ tâm do người gán nhãn ghi lại. |
| False positive · False negative | Phát hiện nhầm · bỏ sót | Vật trang trí bị đếm, hoặc nắp dưới bóng bị mất. |
| Exact-count rate | Tỉ lệ đếm đúng tuyệt đối | Đếm đúng 3 trên 5 ảnh cho tỉ lệ 60%. |

### Chốt cấu hình trước khi chấm

Trên ảnh hiệu chỉnh, đọc HSV tại nền, nắp và các vị trí dưới ánh sáng khác nhau. Đo diện tích của các đường bao ứng viên và xem mặt nạ sau mở, đóng. Sau đó chốt khoảng HSV, kernel và giới hạn diện tích. Số pixel và diện tích phụ thuộc vào độ phân giải. Cố định kích thước hoặc hiệu chỉnh lại khi đổi khoảng cách camera.

Với ảnh thật, chia theo phiên chụp hoặc clip. Nếu lấy các frame sát nhau cho cả hiệu chỉnh lẫn đánh giá, chúng gần như giống nhau và điểm số dễ lạc quan. Sau khi xem tập đánh giá, nếu đổi cấu hình, cần dùng một tập mới để báo kết quả cuối.

### Đếm đúng và khoanh đúng

Sai số tuyệt đối trung bình khi đếm (count MAE) là `sum(|d_i − g_i|) / N`. `d_i` là số dự đoán, `g_i` là số nắp thật trong ảnh thứ `i` và `N` là số ảnh. Đơn vị là nắp/ảnh. Với số thật `[1, 2, 2]` và dự đoán `[1, 1, 4]`, MAE là `(0+1+2)/3 = 1`. Tỉ lệ đếm đúng là `k/N`, với `k` là số ảnh có `d_i = g_i`. Ví dụ này cho `1/3 ≈ 33,3%`.

Một ảnh có thể bỏ sót một nắp và khoanh nhầm một vật khác. Tổng vẫn đúng. Với dữ liệu tự tạo, ta kiểm tra hộp chứa tâm nhãn chuẩn và ghép mỗi hộp với tối đa một tâm chưa ghép. Ví dụ hai nắp có tâm (20,20) và (80,20). Hai hộp bao tâm (20,20) và một đồ vật ở (50,20) sẽ cho một hộp khớp, một phát hiện nhầm và một bỏ sót. Quy tắc đơn giản này hữu ích với các hộp ít chồng nhau, có thể phụ thuộc vào thứ tự ghép khi hộp mơ hồ và chỉ kiểm tra vị trí tâm. CV3 sẽ đánh giá độ khớp hộp bằng tiêu chí chặt hơn.

## Phần 1 – Chuẩn bị dữ liệu và hiệu chỉnh

Thực hiện một phần mỗi buổi. Ô 1–3 dùng ảnh hiệu chỉnh để đọc HSV, diện tích và xác nhận bộ lọc. Ô 4–5 dùng cấu hình đã chốt cho tập đánh giá. Ô 6 chạy quy trình trên các frame liên tiếp. Chỉ cần một notebook Colab.

Nếu thiếu thư viện, chạy ô cài đặt riêng trước Ô 1. Khởi động lại phiên nếu Colab yêu cầu.

```python
%pip install "opencv-python-headless<5" matplotlib
```

### Ô 1 – Nạp thư viện và định nghĩa bộ đếm

Ô đầu tiên. Hàm nhận ảnh BGR và cấu hình. Kết quả là hai mặt nạ một kênh và danh sách hộp theo thứ tự từ trái sang phải.

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def detect_caps(bgr, lower, upper, area_range):
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    raw = cv.inRange(hsv, lower, upper)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    opened = cv.morphologyEx(raw, cv.MORPH_OPEN, kernel)
    clean = cv.morphologyEx(opened, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(
        clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    min_area, max_area = area_range
    boxes = [
        cv.boundingRect(c) for c in contours
        if min_area <= cv.contourArea(c) <= max_area
    ]
    return raw, clean, sorted(boxes)

def annotate(bgr, boxes):
    preview = bgr.copy()
    for x, y, w, h in boxes:
        cv.rectangle(preview, (x, y), (x+w-1, y+h-1), (0, 0, 255), 1)
    cv.putText(preview, f"N = {len(boxes)}", (6, 16),
               cv.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    return preview
```

### Ô 2 – Dựng cảnh hiệu chỉnh có nhãn chuẩn

Sau Ô 1. Ảnh tự tạo có hai nắp xanh, một vật đỏ và vài đốm xanh. Mỗi vật ghi x, y, bán kính và màu BGR.

```python
green = (45, 185, 45)
light_green = (60, 210, 90)
dark_green = (12, 48, 12)
red = (35, 45, 200)

def make_scene(caps, distractors=(), specks=()):
    bgr = np.full((110, 180, 3), 35, dtype=np.uint8)
    for x, y, radius, color in [*caps, *distractors]:
        cv.circle(bgr, (x, y), radius, color, -1)
    for x, y in specks:
        bgr[y, x] = green
    centers = [(x, y) for x, y, _, _ in caps]
    return bgr, centers

cal_bgr, cal_centers = make_scene(
    [(42, 53, 13, green), (105, 62, 15, light_green)],
    [(148, 46, 12, red)],
    [(7, 24), (75, 21), (170, 100)]
)
cal_hsv = cv.cvtColor(cal_bgr, cv.COLOR_BGR2HSV)
for x, y in [*cal_centers, (148, 46), (2, 2)]:
    print((x, y), cal_hsv[y, x])
```

```text
(42, 53) [ 60 193 185]
(105, 62) [ 54 182 210]
(148, 46) [  2 210 200]
(2, 2) [ 0  0 35]
```

### Ô 3 – Chốt khoảng và kiểm tra ảnh trung gian

Sau Ô 2. Chọn H theo hai nắp, đặt cận S để bỏ nền xám và giới hạn diện tích để giữ các vùng kích cỡ nắp. So số đường bao trước khi dọn với số hộp cuối cùng.

```python
# Chốt khoảng HSV và diện tích theo các mẫu ở cảnh hiệu chỉnh.
config = ((45, 90, 70), (80, 255, 255), (150, 1500))
raw, clean, boxes = detect_caps(cal_bgr, *config)
contours, _ = cv.findContours(
    raw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
)
print("Diện tích trước dọn:", sorted(cv.contourArea(c) for c in contours))
print("Nắp hiệu chỉnh:", len(boxes))

fig, axes = plt.subplots(1, 4, figsize=(12, 3))
images = [cv.cvtColor(cal_bgr, cv.COLOR_BGR2RGB), raw, clean,
          cv.cvtColor(annotate(cal_bgr, boxes), cv.COLOR_BGR2RGB)]
for ax, image, title in zip(axes, images, ["Gốc", "Thô", "Dọn", "Hộp"]):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

```text
Diện tích trước dọn: [0.0, 0.0, 0.0, 492.0, 666.0]
Nắp hiệu chỉnh: 2
```

## Phần 2 – Đánh giá trên các ca đã chốt

### Ô 4 – Khai báo ca đánh giá độc lập và cách ghép nhãn

Sau Ô 3. Năm cảnh gồm ảnh rỗng, điều kiện thuận lợi và ba kiểu gây lỗi. Bộ ảnh tự tạo giúp biết chính xác tâm nào thuộc nắp.

```python
cases = {
    "trống": make_scene([], [(75, 55, 13, red)]),
    "đủ sáng": make_scene(
        [(30, 48, 12, green), (87, 54, 14, light_green),
         (144, 68, 13, green)]
    ),
    "bóng tối": make_scene(
        [(50, 60, 13, dark_green), (130, 48, 14, green)]
    ),
    "hai nắp dính": make_scene(
        [(69, 56, 14, green), (90, 56, 14, green)]
    ),
    "bù lỗi": make_scene(
        [(28, 48, 13, green), (76, 66, 13, dark_green)],
        [(139, 57, 13, green)]
    )
}

def match_centers(boxes, centers):
    # Một hộp chỉ khớp tối đa một tâm còn lại.
    remaining = list(centers)
    matched = 0
    for x, y, w, h in boxes:
        for j, (cx, cy) in enumerate(remaining):
            if x <= cx < x+w and y <= cy < y+h:
                matched += 1
                remaining.pop(j)
                break
    return len(boxes)-matched, len(remaining)
```

### Ô 5 – Đo lỗi đếm và xác định trường hợp bù lỗi

Sau Ô 4. Giữ nguyên cấu hình đã chốt. Dòng bù lỗi có số đếm khớp nhưng hộp vẫn sai. Trong hình, dấu cộng xanh lam chỉ tâm nhãn chuẩn.

```python
errors = []
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, (name, (image, centers)) in zip(axes.flat, cases.items()):
    _, _, boxes = detect_caps(image, *config)
    predicted, expected = len(boxes), len(centers)
    fp, fn = match_centers(boxes, centers)
    errors.append(abs(predicted-expected))
    print(f"{name}: đếm={predicted}/{expected}, FP={fp}, FN={fn}")
    view = annotate(image, boxes)
    for center in centers:
        cv.drawMarker(view, center, (255, 100, 0), cv.MARKER_CROSS, 8, 1)
    ax.imshow(cv.cvtColor(view, cv.COLOR_BGR2RGB))
    ax.set_title(name)
for ax in axes.flat:
    ax.axis("off")
errors = np.array(errors)
print(f"MAE: {errors.mean():.2f} nắp/ảnh")
print(f"Đếm đúng: {(errors == 0).mean():.0%}")
plt.tight_layout()
plt.show()
```

```text
trống: đếm=0/0, FP=0, FN=0
đủ sáng: đếm=3/3, FP=0, FN=0
bóng tối: đếm=1/2, FP=0, FN=1
hai nắp dính: đếm=1/2, FP=0, FN=1
bù lỗi: đếm=2/2, FP=1, FN=1
MAE: 0.40 nắp/ảnh
Đếm đúng: 60%
```

## Phần 3 – Đếm theo từng khung hình

### Ô 6 – Dùng cùng quy trình trên từng frame

Sau Ô 5. Tạo sáu frame theo thứ tự thời gian. Nắp thứ nhất dịch dần, nắp thứ hai xuất hiện từ chỉ số 3. Trong video thật, thay nguồn frame tự tạo bằng vòng đọc từ CV1.6 và xử lý ngay khi đọc thành công.

```python
counts = []
for i in range(6):
    caps = [(22 + 10*i, 55, 13, green)]
    if i >= 3:
        caps.append((138, 58, 13, light_green))
    frame, _ = make_scene(caps)
    _, _, frame_boxes = detect_caps(frame, *config)
    counts.append(len(frame_boxes))
print("Số nắp nhìn thấy theo frame:", counts)
plt.imshow(cv.cvtColor(annotate(frame, frame_boxes), cv.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

```text
Số nắp nhìn thấy theo frame: [1, 1, 1, 2, 2, 2]
```

### Ô 7 – So kết quả có và không dọn mặt nạ

Sau Ô 6. Đối chứng giữ nguyên ngưỡng màu và diện tích, chỉ dùng đường bao từ mặt nạ thô. Không đổi cấu hình sau khi xem kết quả. Với mỗi phiên bản, cộng số hộp báo nhầm và số nắp bỏ sót trên các cảnh giữ riêng. Hai phiên bản có thể cho cùng kết quả nếu lọc diện tích đã loại được các đốm.

```python
for use_cleanup in (False, True):
    total_fp = total_fn = 0
    absolute_errors = []
    for image, centers in cases.values():
        raw, _, detected = detect_caps(image, *config)
        if not use_cleanup:
            raw_contours, _ = cv.findContours(
                raw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            minimum, maximum = config[2]
            detected = [cv.boundingRect(c) for c in raw_contours
                        if minimum <= cv.contourArea(c) <= maximum]
        fp, fn = match_centers(detected, centers)
        total_fp += fp
        total_fn += fn
        absolute_errors.append(abs(len(detected) - len(centers)))
    print(use_cleanup, round(float(np.mean(absolute_errors)), 2),
          total_fp, total_fn)
```

Mỗi dòng lần lượt ghi có dọn mặt nạ hay không, MAE, tổng FP và tổng FN.

```text
False 0.4 1 3
True 0.4 1 3
```

**Tự kiểm tra.** Báo MAE, tổng FP, tổng FN cho cả hai cấu hình. Nếu kết quả bằng nhau, nêu một lỗi mặt nạ mà tập hiện tại chưa phân biệt được, rồi thiết kế cảnh mới và xác định tiêu chí trước khi chạy.

## Phân tích lỗi và báo cáo dự án

Trong năm cảnh tự tạo, chỉ hai cảnh đếm lệch một nắp nên MAE là 0,40 nắp/ảnh. Cảnh bù lỗi vẫn được tính trong ba cảnh đếm đúng, dù có một phát hiện nhầm và một bỏ sót. Lấy các số này làm kết quả kiểm thử của bộ ảnh mẫu. Để biết sai số khi dùng camera thật, chạy lại cách đánh giá trên các phiên tự chụp.

| Quan sát | Bước cần mở lại | Hướng thử trên tập hiệu chỉnh |
|---|---|---|
| Vật tối biến mất | HSV tại tâm và mặt nạ thô. | Cải thiện đèn hoặc thử hạ cận V và kiểm tra nền. |
| Hai nắp dính chỉ cho một hộp | Mặt nạ trước và sau dọn. | Tăng khoảng cách vật, thử giảm kernel đóng nếu bước đó làm dính. |
| Vết xanh nhỏ biến mất khỏi mặt nạ | Mặt nạ sau mở và diện tích ứng viên. | Xác nhận đó là nhiễu hay vật thật nhỏ. |
| Vật lạ cùng màu vẫn được đếm | Hộp sai trên ảnh gốc. | Thử thêm ràng buộc hình dạng hoặc vùng quan tâm. |
| Đếm đúng nhưng hộp lệch | So từng hộp với tâm nắp. | Báo lỗi vị trí cạnh số đếm. |

Nộp notebook chạy từ đầu tới cuối, ảnh trung gian cho ít nhất một ca đạt và một ca lỗi, bảng số thật và số dự đoán theo ảnh, MAE, tỉ lệ đếm đúng và nhận xét vị trí hộp. Ghi cấu hình, nguồn ảnh và cách chia dữ liệu. Với chuỗi frame, báo dãy số lượng theo frame. Tổng dãy này đếm số lần vật được nhìn thấy qua các frame. Nếu cần đếm số vật đi qua một vạch, cần liên kết vật giữa các frame và quy tắc đếm vạch.

## Ứng dụng thực tế

- Đếm chi tiết theo màu trong khay khi camera và ánh sáng cố định.
- Tìm các con dấu màu trong vùng nhất định của tài liệu đã quét.
- Theo dõi vị trí dấu màu trên thiết bị trong cảnh ít vật gây nhiễu.

## Tóm tắt

1. Đặc tả điều kiện và đầu ra trước khi chọn ngưỡng.
2. Quan sát ảnh trung gian để xác định nguyên nhân đếm sai.
3. Chốt tham số trước khi chạy tập đánh giá.
4. Báo lỗi đếm và đối chiếu vị trí.
5. Mỗi frame cho một kết quả về các vật đang nhìn thấy.

```text
Hiệu chỉnh → chốt HSV, kernel, diện tích
Ảnh BGR → HSV → mặt nạ → dọn → đường bao → hộp + đếm
Nhãn chuẩn + dự đoán → MAE, tỉ lệ đúng và lỗi vị trí
```

## Trắc nghiệm

### Nhớ và hiểu

1. Đầu ra chính của bộ đếm với mỗi frame là gì? **A.** Một mô hình đã huấn luyện · **B.** Vị trí và số nắp thấy trong frame · **C.** Số ảnh Colab · **D.** Số vật duy nhất toàn clip
2. Tập nào dùng để chọn khoảng HSV? **A.** Tập hiệu chỉnh · **B.** Tập đánh giá cuối · **C.** Mọi ảnh sau khi báo điểm · **D.** Chỉ ảnh trống trong tập đánh giá
3. Phát hiện nhầm là ví dụ nào? **A.** Nắp tối bị bỏ · **B.** Một nắp sáng được khoanh đúng · **C.** Vật nền bị đếm thành nắp · **D.** Đọc lại cùng một file
4. MAE của số đếm có đơn vị gì? **A.** Nắp/ảnh · **B.** Pixel · **C.** Độ · **D.** FPS

### Vận dụng

5. Số thật [2,1], dự đoán [1,3]. MAE bằng bao nhiêu? **A.** 0,5 · **B.** 1 · **C.** 1,5 · **D.** 3
6. Nắp bị mất ngay trên mặt nạ thô. Bước nào nên kiểm tra đầu tiên? **A.** FPS video · **B.** Cận H, S, V tại tâm nắp · **C.** Hộp hiển thị · **D.** Chữ trên ảnh
7. Dãy số đếm qua ba frame là [2,2,2]. Kết luận nào chắc chắn? **A.** Có sáu nắp khác nhau · **B.** Video dài ba giây · **C.** Mỗi frame có hai phát hiện · **D.** Cả ba frame đều đếm đúng
8. Bộ đánh giá có 4 ảnh đếm đúng trên 5 ảnh. Tỉ lệ đúng là gì? **A.** 20% · **B.** 40% · **C.** 75% · **D.** 80%

### Phân tích

9. Có hai nắp thật. Một nắp bị bỏ, một đồ xanh bị đếm nhầm. Kết quả nào đúng? **A.** Sai số đếm 0, một nhầm và một sót · **B.** Sai số đếm 1, không có nhầm · **C.** Sai số đếm 2, không có sót · **D.** Cả hai hộp đều đúng
10. Các ảnh hiệu chỉnh và đánh giá lấy xen kẽ cùng một clip. Vấn đề gì dễ xảy ra? **A.** Màu BGR tự đảo · **B.** Điểm đánh giá lạc quan vì hai tập rất giống nhau · **C.** Không thể tính MAE · **D.** FPS ghi luôn sai

## Bài tập thực hành

### Bài 1 · Đọc diện tích và kích thước ứng viên

Sau Ô 3. In diện tích đa giác và kích thước hộp cho từng contour ở ảnh hiệu chỉnh. Nhận ra vì sao đốm đơn bị loại.

```python
# TODO: Duyệt contours của Ô 3, in diện tích và boundingRect.
```

### Bài 2 · Đánh giá một phiên chụp thật

Sau Ô 3. Chụp hai phiên, mỗi phiên có các cảnh 0–4 nắp. Dùng phiên đầu hiệu chỉnh cấu hình theo màu, kích thước thật. Tải các ảnh đánh giá lên Colab. Lập danh sách tên ảnh và số nắp đọc bằng mắt, chốt trước khi chạy. Báo MAE và xem hộp trên ít nhất một ảnh khó. Dữ liệu do bạn tự chụp.

```python
# TODO: Điền đường dẫn và số thật, chốt cấu hình từ phiên hiệu chỉnh.
# TODO: Chạy bộ đếm và ghi sai số tuyệt đối từng ảnh.
```

### Bài 3 · Thêm ràng buộc hình dạng

Sau Ô 5. Khảo sát một dấu xanh dài dễ bị đếm nhầm. Đề xuất quy tắc hình học, chọn tham số trên ảnh hiệu chỉnh mới và kiểm tra trên một ảnh riêng chứa cả nắp lẫn vật dài. Báo số nhầm, số sót và một giới hạn còn lại.

```python
# TODO: Tạo phiên hiệu chỉnh, chọn quy tắc hình và kiểm tra ở cảnh mới.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Tập nào dùng chọn ngưỡng? | Tập hiệu chỉnh. |
| MAE đo gì? | Trung bình độ lớn lỗi đếm. |
| Vì sao xem hộp bên cạnh tổng? | Một phát hiện nhầm có thể bù một bỏ sót. |
| Xem đâu khi vật tối mất? | HSV và mặt nạ thô. |
| Cộng đếm qua frame cho gì? | Tổng số lượt vật được phát hiện theo frame. |

## Đọc thêm và chuẩn bị bài sau

CV1.8 xem lại ca bỏ sót nắp trong bóng tối từ phía cảm biến. Vì sao cùng một chiếc nắp có thể cho giá trị pixel khác nhau dù vật và cấu hình bộ đếm vẫn như cũ? [Đường bao trong OpenCV](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html)

## Đáp án và lời giải

### Trắc nghiệm

1. **B** — Hộp và số lượng gắn với một frame. A không dùng trong pipeline, C không phải đầu ra, D cần theo dõi vật.
2. **A** — Hiệu chỉnh dùng để chọn cấu hình. B và D lấy dữ liệu chấm điểm, C làm kết quả báo cáo mất tính độc lập.
3. **C** — Vật nền là dự đoán dương sai. A là bỏ sót, B là phát hiện đúng, D là thao tác đọc.
4. **A** — Sai số số lượng chia theo số ảnh. B đo vị trí, C đo góc, D đo nhịp khung hình.
5. **C** — Lỗi tuyệt đối là 1 và 2, trung bình 1,5. A tương ứng sai số có dấu trung bình, B lấy một ảnh, D là tổng.
6. **B** — Lọc HSV tạo mặt nạ thô. A và D không tham gia lọc, C xảy ra sau.
7. **C** — Các số mô tả đầu ra mỗi frame. A cần liên kết, B cần nhịp phát, D cần nhãn chuẩn.
8. **D** — 4 chia 5 bằng 80%. A là tỉ lệ sai, B và C không ứng với mẫu số 5 và tử số 4.
9. **A** — Hai lỗi bù tổng số. B và C tính sai tổng, D bỏ qua hộp nhầm.
10. **B** — Các frame gần nhau thường cùng camera, vật và ánh sáng. A và D không do cách chia, C vẫn tính được nhưng điểm kém đại diện.

### Bài 1 · Đọc diện tích và kích thước ứng viên

Đốm một pixel có hộp 1 × 1 nhưng diện tích đa giác bằng 0.

```python
for c in sorted(contours, key=lambda c: cv.boundingRect(c)[0]):
    print(cv.contourArea(c), cv.boundingRect(c))
```

### Bài 2 · Đánh giá một phiên chụp thật

Cấu hình mẫu dùng được để chạy thử mã. Với ảnh thật, điền khoảng HSV và diện tích bạn đã đo trên phiên hiệu chỉnh, rồi điền nhãn của phiên đánh giá.

```python
real_labels = [("anh_trong.jpg", 0), ("anh_hai_nap.jpg", 2)]
real_config = config
real_errors = []
for path, expected in real_labels:
    photo = cv.imread(path)
    if photo is None:
        raise FileNotFoundError(path)
    _, _, boxes = detect_caps(photo, *real_config)
    real_errors.append(abs(len(boxes)-expected))
    print(path, len(boxes), expected)
    view = annotate(photo, boxes)
    plt.imshow(cv.cvtColor(view, cv.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
print("MAE:", np.mean(real_errors))
```

### Bài 3 · Thêm ràng buộc hình dạng

Một lời giải dùng tỉ lệ cạnh dài chia cạnh ngắn. Chốt giới hạn 1,5 từ ví dụ hiệu chỉnh. Vật lạ tròn vẫn có thể lọt.

```python
def roundish(boxes, max_ratio):
    return [
        (x, y, w, h) for x, y, w, h in boxes
        if max(w, h) / min(w, h) <= max_ratio
    ]

sample, _ = make_scene([(38, 50, 12, green)])
cv.rectangle(sample, (85, 35), (135, 46), green, -1)
_, _, sample_boxes = detect_caps(sample, *config)
print("Hộp hiệu chỉnh:", sample_boxes)
max_ratio = 1.5

check, centers = make_scene([(62, 72, 15, light_green)])
cv.rectangle(check, (98, 22), (154, 31), light_green, -1)
_, _, all_boxes = detect_caps(check, *config)
print("FP, FN trước:", match_centers(all_boxes, centers))
print("FP, FN sau:", match_centers(roundish(all_boxes, max_ratio), centers))
```
