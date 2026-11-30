# Bài CV1.11 – Ghép điểm, RANSAC và homography

## Sau bài này bạn có thể

- Ghép điểm bằng bộ mô tả và lọc cặp khó phân biệt bằng phép thử tỉ số.
- Dùng RANSAC để ước lượng homography từ các cặp có thể bị sai.
- Báo số cặp ứng viên, tỉ lệ inlier và sai số chiếu theo pixel.
- Kiểm tra sai lệch khi hai vùng ảnh dịch chuyển theo hai quy luật khác nhau do thị sai.

## Ôn nhanh

Ôn tọa độ và phép phối cảnh ở CV1.5, bộ mô tả và khoảng cách ở CV1.10. Buổi 1 ghép và kiểm tra hình học. Buổi 2 chồng ảnh, tạo thị sai mô phỏng và phân tích lỗi theo vùng.

## Tình huống thực tế

Bạn có hai ảnh chụp một bảng hướng dẫn. Một phần bảng xuất hiện ở cả hai ảnh. Nhiều ô giống nhau khiến vài cặp được ghép nhầm. Bên cạnh bảng có vật đặt gần máy ảnh hơn. Làm sao biết phép căn chỉnh phù hợp với phần nào của ảnh?

## Trực giác

Khi hai bản in chồng lên nhau, bạn có thể căn theo một vài góc chữ. Một góc chữ trông giống nhiều góc khác. Nếu phần lớn nét chữ cùng khớp sau một lần căn, chúng ủng hộ cùng một phép biến đổi. Nếu còn một vật ở lớp khác, căn bảng xong vật đó vẫn có thể lệch.

## Lý thuyết và ví dụ tính tay

| Thuật ngữ | Nghĩa và ví dụ |
|---|---|
| Feature matching (ghép điểm đặc trưng) | Đề xuất cặp từ khoảng cách giữa các descriptor. Một góc nhãn trong hai ảnh có mô tả gần nhau. |
| Ratio test (phép thử tỉ số) | So láng giềng gần nhất với láng giềng thứ hai. Nếu cả hai gần như bằng nhau, cặp khó phân biệt. |
| Homography (phép chiếu xạ phẳng) | Ma trận ánh xạ tọa độ giữa hai hình chiếu của cùng mặt phẳng. Ví dụ căn ảnh tờ giấy chụp nghiêng. |
| Reprojection error (sai số chiếu lại) | Khoảng cách từ điểm dự đoán đến điểm quan sát ở ảnh đích. |
| RANSAC (đồng thuận mẫu ngẫu nhiên) | Thử mô hình từ mẫu nhỏ, rồi đếm các cặp phù hợp với mỗi mô hình. |
| Inlier (điểm khớp phù hợp mô hình) | Cặp phù hợp ngưỡng sai số của phép biến đổi đang xét. Một cặp đúng trên vật gần vẫn có thể bị loại khi mô hình được khớp với bảng phía xa. |
| Parallax (thị sai) | Khi máy ảnh đổi vị trí, vật gần và vật xa có thể dịch khác nhau trong ảnh. Đưa ngón tay trước cửa sổ rồi di chuyển đầu để quan sát. |

### Từ mô tả đến phép chiếu

Chấp nhận cặp có `d1 < 0,75*d2`, trong đó `d1`, `d2` là hai khoảng cách nhỏ nhất trong cùng loại descriptor. Tỉ số không đơn vị. Ví dụ `d1 = 18`, `d2 = 30` theo khoảng cách Hamming thì `18/30 = 0,60` và cặp qua lọc. Với `d1 = 25`, tỉ số là khoảng 0,83 và cặp bị loại. So bằng phép nhân còn xử lý được trường hợp hai khoảng cách cùng bằng 0.

Với điểm nguồn `(x, y)` tính bằng pixel, nhân ma trận `H` kích thước 3 × 3 với cột `[x, y, 1]` để được `[a, b, c]`. Khi `c` khác 0, tọa độ đích là `(a/c, b/c)` pixel. Với `H = [[1, 0, 5], [0, 1, 2], [0, 0, 1]]`, điểm `(3, 4)` cho `[8, 6, 1]`, tức `(8, 6)`. Nhân toàn bộ `H` với cùng một hệ số khác 0 vẫn cho cùng phép chiếu. Ước lượng cần ít nhất bốn cặp ở cấu hình không suy biến, chẳng hạn bốn góc của một mặt phẳng có diện tích.

### Kiểm tra cặp và vùng ảnh

RANSAC thử các nhóm nhỏ, đo sai số chiếu lại và tìm nhóm cặp có đồng thuận. Ví dụ dự đoán `(8, 6)` và quan sát `(11, 10)` lệch `sqrt(3² + 4²) = 5` pixel, vượt ngưỡng 3 pixel. Tỉ lệ inlier bằng số cặp được mô hình chấp nhận chia cho số cặp đưa vào RANSAC. 24 trên 30 cặp cho 0,8. Tỉ lệ này cần đọc cùng số cặp, độ phủ vị trí và sai số trên vùng kiểm tra. Một phép homography cũng có thể mô tả cảnh nhiều độ sâu khi camera lý tưởng chỉ xoay quanh tâm chiếu. Khi tâm camera tịnh tiến, hãy kiểm tra thị sai.

```text
Mô tả → hai láng giềng → lọc tỉ số → RANSAC → H và cờ inlier
                                                ↓
                                  chiếu điểm và xem ảnh chồng
```

## Thực hành trên Colab

### Ô chuẩn bị – Cài thư viện nếu thiếu

Nếu notebook mới báo thiếu thư viện, chạy ô cài đặt riêng rồi chạy lại từ Ô 1. Bỏ qua nếu các thư viện đã có sẵn.

```python
%pip install "opencv-python-headless<5" matplotlib scikit-image
```

### Ô 1 – Tạo ảnh đích có chồng lấn và mốc chuẩn

Ảnh xám 512 × 512 từ scikit-image được chiếu lên khung cùng kích thước bằng ma trận biết trước. Các mốc chuẩn sẽ dùng để đánh giá độc lập với các cặp ghép. Đầu ra có hai shape giống nhau. [Nguồn ảnh camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera)

```python
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

cv.setRNGSeed(7)
source = data.camera()
h, w = source.shape
corners = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
quad = np.float32([[38, 14], [505, 38], [472, 500], [18, 469]])
known = cv.getPerspectiveTransform(corners, quad)
target = cv.warpPerspective(source, known, (w, h))
checks = np.float32([[90, 90], [420, 90], [420, 410], [90, 410]])
print(source.shape, target.shape)
```

```text
(512, 512) (512, 512)
```

### Ô 2 – Ghép ORB và ước lượng phép chiếu

Chạy sau Ô 1. Đầu vào gồm hai ảnh xám. Hàm trả ma trận, cờ inlier, điểm và danh sách cặp để dùng ở các ô sau. Với ảnh mẫu, cần thu được ít nhất bốn inlier.

```python
orb = cv.ORB_create(nfeatures=1000)

def estimate(left, right, ratio=0.75, tolerance=3.0):
    k1, d1 = orb.detectAndCompute(left, None)
    k2, d2 = orb.detectAndCompute(right, None)
    if d1 is None or d2 is None or len(d2) < 2:
        raise ValueError("Ảnh thiếu descriptor để so hai láng giềng.")
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    pairs = matcher.knnMatch(d1, d2, k=2)
    good = [a for a, b in pairs if a.distance < ratio * b.distance]
    if len(good) < 4:
        raise ValueError("Cần ít nhất bốn cặp qua lọc.")
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    matrix, flags = cv.findHomography(src, dst, cv.RANSAC, tolerance)
    if matrix is None or flags is None or int(flags.sum()) < 4:
        raise ValueError("Không tìm được homography đủ đồng thuận.")
    return matrix, flags.ravel().astype(bool), k1, k2, good

model, inliers, keys1, keys2, matches = estimate(source, target)
print("Ứng viên:", len(matches), "inlier:", int(inliers.sum()))
print(f"Tỉ lệ inlier: {inliers.mean():.2f}")
```

```text
Ứng viên: 503 inlier: 482
Tỉ lệ inlier: 0.96
```

### Ô 3 – Kiểm tra mốc giữ riêng và ảnh chồng

Chạy sau Ô 2. Sai số giữ riêng đo khoảng cách giữa vị trí chiếu bởi ma trận ước lượng và ma trận dùng để tạo ảnh. Dải vài pixel là hợp lý với ảnh mẫu. Số cặp và độ chính xác thay đổi theo phiên bản.

```python
def project(points, matrix):
    return cv.perspectiveTransform(points[None], matrix)[0]

reference = project(checks, known)
predicted = project(checks, model)
errors = np.linalg.norm(predicted - reference, axis=1)
print("Sai số mốc giữ riêng (px):", [round(float(e), 2) for e in errors])

aligned = cv.warpPerspective(source, model, (w, h))
overlay = cv.addWeighted(aligned, 0.5, target, 0.5, 0)
links = cv.drawMatches(
    source, keys1, target, keys2, matches[:50], None,
    matchesMask=inliers[:50].astype(int).tolist(),
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(cv.cvtColor(links, cv.COLOR_BGR2RGB))
axes[0].set_title("Inlier trong 50 cặp đầu")
axes[1].imshow(overlay, cmap="gray")
axes[1].set_title("Chiếu ảnh nguồn chồng ảnh đích")
for ax in axes:
    ax.axis("off")
plt.show()
```

```text
Sai số mốc giữ riêng (px): [0.07, 0.28, 0.06, 0.44]
```

### Ô 4 – Đo lỗi theo hai vùng có thị sai mô phỏng

Chạy sau Ô 3. Nửa phải ảnh đích dịch thêm 24 pixel theo chiều ngang, tạo mô phỏng đơn giản của lớp gần. Đánh giá lại bằng các mốc xa ranh giới. Đọc cả sai số từng nhóm và tỉ lệ toàn ảnh.

```python
shift = np.float32([[1, 0, 24], [0, 1, 0]])
shifted_target = cv.warpAffine(target, shift, (w, h))
two_layers = target.copy()
two_layers[:, 256:] = shifted_target[:, 256:]

mixed_model, mixed_inliers, *_ = estimate(source, two_layers)
mixed_reference = reference.copy()
right = reference[:, 0] >= 256
mixed_reference[right, 0] += 24
mixed_errors = np.linalg.norm(
    project(checks, mixed_model) - mixed_reference, axis=1
)
print(f"Tỉ lệ inlier toàn ảnh: {mixed_inliers.mean():.2f}")
print(f"Sai số trái/phải (px): {mixed_errors[~right].mean():.2f} / "
      f"{mixed_errors[right].mean():.2f}")
mixed_overlay = cv.addWeighted(
    cv.warpPerspective(source, mixed_model, (w, h)), 0.5,
    two_layers, 0.5, 0
)
plt.imshow(mixed_overlay, cmap="gray")
plt.title("Ảnh chồng khi hai vùng dịch khác nhau")
plt.axis("off")
plt.show()
```

```text
Tỉ lệ inlier toàn ảnh: 0.77
Sai số trái/phải (px): 19.45 / 3.46
```

Mô hình thường căn tốt hơn ở một vùng và để lại lệch ở vùng còn lại. Hãy nhìn vùng chữ hoặc đường biên có hai nét song song. Thí nghiệm dùng hai lớp dịch khác nhau để thấy giới hạn của một phép chiếu duy nhất. Camera thật có thể tạo dịch chuyển liên tục theo độ sâu.

## Phân tích lỗi

- **Thiếu cặp qua lọc.** Kiểm tra mức chồng lấn và số descriptor. Sau đó thử ảnh sắc nét hơn hoặc thay đổi ngưỡng tỉ số có kiểm soát.
- **Nhiều inlier nhưng các điểm dồn quanh một vùng.** Vẽ phân bố và đo mốc ngoài vùng đó. Phép chiếu có thể sai khi ngoại suy.
- **Ảnh ghép lệch theo một vùng có độ sâu khác.** So sai số theo vùng thay vì chỉ xem tỉ lệ toàn ảnh.
- **Lệch toàn bộ sau khi chiếu.** Xác nhận chiều ma trận. Mã dùng điểm nguồn để dự đoán tọa độ ở ảnh đích.

## Ứng dụng

- Căn ảnh hai lần chụp cùng tài liệu phẳng.
- Ghép ảnh toàn cảnh từ camera quay quanh tâm chiếu.
- Xác định vị trí nhãn phẳng đã biết trên ảnh hàng hóa.

## Tóm tắt

- Khoảng cách bộ mô tả đề xuất cặp, hình học kiểm tra cặp.
- RANSAC trả ma trận và nhóm phù hợp với mô hình.
- Tỉ lệ inlier cần đi cùng số cặp, độ phủ và sai số giữ riêng.
- Thị sai có thể làm một phép chiếu khớp vùng này và lệch vùng khác.

```text
Ghép điểm → lọc mơ hồ → ước lượng H → kiểm tra vùng chồng lấn
```

## Trắc nghiệm

1. (Hiểu) Hamming dùng cho bộ mô tả nào trong bài? A. Harris · B. SIFT · C. ORB · D. Tọa độ.
2. (Hiểu) Mục đích của ratio test là gì? A. Chọn cặp ít mơ hồ · B. Chỉnh gamma · C. Đổi kích thước ảnh · D. Tính FPS.
3. (Hiểu) Homography liên hệ gì trong thí nghiệm? A. Hai histogram · B. Hai vùng chiếu của mặt phẳng · C. Hai codec · D. Hai FPS.
4. (Hiểu) Cờ inlier chỉ gì? A. Độ sâu · B. Màu · C. Kích thước điểm · D. Tính phù hợp với mô hình.
5. (Vận dụng) Với khoảng cách 12 và 20, tỉ số là gì? A. 0,4 · B. 0,6 · C. 1,2 · D. 1,67.
6. (Vận dụng) `[12, 6, 3]` chiếu tới tọa độ nào? A. `(12, 6)` · B. `(3, 6)` · C. `(4, 2)` · D. `(36, 18)`.
7. (Vận dụng) Có 36 inlier trên 48 cặp. Tỉ lệ là bao nhiêu? A. 0,75 · B. 0,12 · C. 1,33 · D. 0,25.
8. (Vận dụng) Sai số theo hai trục là 6 và 8 pixel. Sai số Euclid là gì? A. 8 · B. 14 · C. 100 · D. 10 pixel.
9. (Phân tích) 30 cặp đều nằm dọc theo một mép thẳng. Bước nào phù hợp? A. Chấp nhận H vì có hơn 4 cặp · B. Bỏ phần kiểm tra · C. Tìm thêm cặp trải trên mặt phẳng · D. Đổi ảnh sang RGB.
10. (Phân tích) Căn bảng xa xong mà vật gần còn lệch khi camera tịnh tiến. Nên kiểm tra gì trước? A. Thị sai và sai số theo vùng · B. Bit màu · C. FPS · D. Kích thước tệp.

## Bài tập thực hành

### Cơ bản

Sau Ô 3, dùng bốn mốc chuẩn. In sai số lớn nhất và tính thêm độ lệch theo từng trục.

```python
# TODO: Trừ predicted - reference và tìm sai số lớn nhất.
```

### Trung bình

Thay ảnh đầu bằng một trang chữ thật, tạo bản nghiêng rồi đo tỉ lệ inlier và sai số trên bốn mốc giữ riêng. [Nguồn ảnh page](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page)

```python
page = data.page()
# TODO: Tạo bốn cặp góc, chiếu nghiêng rồi gọi estimate.
```

### Thử thách

Sau Ô 4, so ba độ dịch lớp gần. Tiêu chí là báo số cặp, tỉ lệ inlier và sai số từng vùng cho mỗi độ dịch, kèm một ảnh chồng minh họa.

```python
# TODO: Thay độ dịch theo chiều ngang và đo lại trên cùng các mốc.
```

## Flashcard

| Mặt trước | Mặt sau |
|---|---|
| Vì sao so khoảng cách thứ nhất với thứ hai? | Đo mức mơ hồ của cặp tốt nhất. |
| RANSAC đo đồng thuận bằng gì? | Số cặp phù hợp với mô hình theo ngưỡng sai số. |
| Tối thiểu bao nhiêu cặp để ước lượng H? | Bốn cặp ở cấu hình không suy biến. |
| Sau khi nhân H cần làm gì? | Chia hai tọa độ đầu cho tọa độ thứ ba. |
| Vì sao H có thể sai ở vật gần? | Thị sai làm các độ sâu dịch khác nhau. |

## Đọc thêm và chuẩn bị bài sau

CV2.1 dùng phép tích chập để xây biểu diễn ảnh. CV5 phân tích sâu hơn khi camera dịch chuyển và cảnh có nhiều độ sâu. [Ghép đặc trưng và homography trong OpenCV](https://docs.opencv.org/4.x/d7/dff/tutorial_feature_homography.html)

## Đáp án và lời giải

1. **C.** ORB lưu bit. A chỉ phát hiện điểm trong bài trước, B dùng Euclid, D là vị trí.
2. **A.** Cặp rõ ràng có khoảng cách tốt nhất nhỏ hơn đáng kể. B, C và D là thao tác khác.
3. **B.** H nối các tọa độ tương ứng. A là phân bố mức xám, C và D thuộc video.
4. **D.** Inlier qua ngưỡng sai số của mô hình. A, B và C là thuộc tính khác.
5. **B.** 12 chia 20 bằng 0,6. A là phần chênh tương đối, C và D dùng phép chia khác.
6. **C.** Chia cả 12 và 6 cho 3. A bỏ chuẩn hóa, B chọn sai thành phần, D nhân.
7. **A.** 36 chia 48 là 0,75. B lấy phần chênh dưới dạng thập phân sai, C chia ngược, D là tỉ lệ bị loại.
8. **D.** Căn của 36 + 64 là 10. A lấy một trục, B cộng trực tiếp, C chưa lấy căn.
9. **C.** Cần cặp phân bố hai chiều. A bỏ qua cấu hình suy biến, B bỏ đánh giá, D chỉ đổi biểu diễn màu.
10. **A.** Độ sâu làm vị trí thay đổi khác nhau. B, C và D thiếu thông tin hình học.

### Lời giải thực hành

Chạy sau các ô chính. Với ảnh trang chữ, cấu hình dễ ghép hơn nếu khung mới gần khung cũ. Khi đánh giá, dùng mốc trong vùng chữ và ghi sai số tính bằng pixel.

```python
print("Lệch x, y theo mốc:", np.round(predicted - reference, 2))
print("Lớn nhất:", round(float(errors.max()), 2))

page = data.page()
ph, pw = page.shape
origin = np.float32([[0, 0], [pw-1, 0], [pw-1, ph-1], [0, ph-1]])
dest = np.float32([[8, 4], [pw-5, 8], [pw-9, ph-4], [5, ph-8]])
warp = cv.getPerspectiveTransform(origin, dest)
tilted = cv.warpPerspective(page, warp, (pw, ph))
estimated, flags, *_ = estimate(page, tilted)
probes = np.float32([[40, 45], [pw-45, 45],
                     [pw-45, ph-45], [40, ph-45]])
print(flags.mean(), np.linalg.norm(
    project(probes, estimated) - project(probes, warp), axis=1
))
```

```python
for dx in (0, 12, 24):
    translate = np.float32([[1, 0, dx], [0, 1, 0]])
    changed = target.copy()
    changed[:, 256:] = cv.warpAffine(target, translate, (w, h))[:, 256:]
    fitted, accepted, *_ = estimate(source, changed)
    expected = reference.copy()
    expected[right, 0] += dx
    residual = np.linalg.norm(project(checks, fitted) - expected, axis=1)
    print(dx, len(accepted), round(accepted.mean(), 2),
          round(residual[~right].mean(), 2), round(residual[right].mean(), 2))
    if dx == 24:
        reprojected = cv.warpPerspective(source, fitted, (w, h))
        plt.imshow(cv.addWeighted(reprojected, 0.5, changed, 0.5, 0),
                   cmap="gray")
        plt.title("Độ dịch lớp phải 24 px")
        plt.axis("off")
        plt.show()
```
