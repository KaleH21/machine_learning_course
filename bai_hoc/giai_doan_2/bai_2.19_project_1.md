# Bài 2.19 – Project 1: Dự đoán giá nhà và chấm điểm tín dụng

> **Giai đoạn 2 – Machine Learning cổ điển** · Thời lượng: 3 buổi · Hình thức mở đầu: *Nhập vai nhận dự án*

## 🎯 Mục tiêu

Tự làm **trọn vẹn hai dự án ML** từ dữ liệu thô đến mô hình có thể bàn giao, dùng mọi kiến thức của Giai đoạn 2:

| | Phần A: Giá nhà | Phần B: Tín dụng |
|---|---|---|
| Loại bài toán | Hồi quy | Phân loại (mất cân bằng) |
| Dữ liệu | California Housing (bài 1.12) | German Credit (bài 2.4) |
| Thước đo chính | MAE | Chi phí kinh doanh (+ AUC) |
| Bài học trọng tâm | Đặc trưng, boosting, phân tích lỗi | Ngưỡng theo chi phí, giải thích mô hình |

**Chia buổi:**
- **Buổi 1:** Phần A (giá nhà).
- **Buổi 2:** Phần B (tín dụng).
- **Buổi 3:** Hoàn thiện báo cáo, notebook, đưa lên GitHub, luyện "bảo vệ dự án" (mục 6).

> **Cách học bài này:** Mỗi bước có **yêu cầu** và **gợi ý**. Hãy **tự làm trước**. "Lời giải tham khảo" nằm dưới các tiêu đề riêng. Trong Notion, chuyển các tiêu đề đó thành **Toggle heading** để giấu đi.

---

## 1. Nhập vai: Hai "khách hàng"

Bạn là ML Engineer tại một công ty tư vấn dữ liệu. Tuần này bạn nhận hai dự án.

**Khách hàng 1: Công ty bất động sản**

> *"Chúng tôi cần công cụ ước giá nhà theo khu vực cho đội môi giới. Yêu cầu: sai số trung bình càng nhỏ càng tốt; cho biết công cụ hay sai ở đâu để môi giới cẩn thận; và giải thích yếu tố nào ảnh hưởng giá."*

**Khách hàng 2: Ngân hàng**

> *"Chúng tôi muốn hệ thống chấm điểm hồ sơ vay. Theo kinh nghiệm, cho một khách xấu vay gây thiệt hại gấp 5 lần so với từ chối nhầm một khách tốt. Hãy đề xuất mô hình và ngưỡng duyệt hồ sơ giúp giảm tổng thiệt hại. Chúng tôi cũng cần biết hệ thống dựa vào yếu tố gì để quyết định."*

---

## 2. Yêu cầu chung và tiêu chí chấm

**Quy tắc bắt buộc:**
1. Chia train/test **ngay từ đầu**. Test chỉ mở **một lần** ở bước đánh giá cuối.
2. Mọi lựa chọn (đặc trưng, mô hình, siêu tham số, ngưỡng) dựa trên **cross-validation trên train**. Hai phần của project dùng cách chia CV xáo trộn để mô phỏng dự đoán cho mẫu mới từ cùng nguồn.
3. Mọi bước tiền xử lý "học" từ dữ liệu nằm trong **Pipeline**.
4. Luôn so với **mốc** (baseline).
5. Notebook chạy lại từ đầu đến cuối không lỗi (`Runtime → Restart and run all`).

**Tiêu chí tự chấm (mỗi phần):**

| Tiêu chí | Đạt khi |
|---|---|
| Quy trình | Không rò rỉ: chia trước, pipeline, CV trên train, test dùng một lần |
| So sánh | Ít nhất 3 mô hình + mốc, so bằng CV, có trung bình ± độ lệch chuẩn |
| Cải thiện | Có ít nhất 1 cải tiến được **kiểm chứng** (đặc trưng hoặc tinh chỉnh) |
| Đánh giá | Kết quả test bằng chỉ số phù hợp bài toán, kèm diễn giải bằng lời |
| Phân tích lỗi / giải thích | Mô hình sai ở đâu (A); dựa vào yếu tố gì (A, B) |
| Bàn giao | Lưu mô hình bằng joblib, có ví dụ dự đoán cho dữ liệu mới |
| Báo cáo | Người không chuyên đọc hiểu; nêu rõ **giới hạn** của mô hình |

---

## PHẦN A: DỰ ĐOÁN GIÁ NHÀ

### A1. Chuẩn bị và chia dữ liệu

Dùng đúng hai tệp California Housing đã khóa ở bài 1.12. Tệp train là nguồn để khám phá, chọn đặc trưng, so sánh mô hình và tinh chỉnh. Giữ riêng tệp test đến A5. Phạm vi dự án gồm các khu có giá ghi nhận dưới 500.001 USD theo quy tắc đã chốt ở bài 1.12. Đổi giá sang nghìn USD sau khi lọc.

### Lời giải tham khảo A1

```python
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

nguon = "https://download.mlcc.google.com/mledu-datasets/"
cot_goc = ["kinh_do", "vi_do", "tuoi_nha", "tong_phong", "tong_phong_ngu",
           "dan_so", "so_ho", "thu_nhap", "gia_nha"]

def doc_du_lieu_nha(ten_tep):
    raw = pd.read_csv(nguon + ten_tep)
    raw.columns = cot_goc
    duoi_tran = raw.loc[raw["gia_nha"] < 500001].copy()
    so_loai = len(raw) - len(duoi_tran)
    duoi_tran["gia_nha"] = duoi_tran["gia_nha"] / 1000
    return duoi_tran, so_loai

train_raw, so_loai_train = doc_du_lieu_nha("california_housing_train.csv")
print(train_raw.shape, "Dòng train chạm trần:", so_loai_train)
```

```text
(16186, 9) Dòng train chạm trần: 814
```

### A2. Tạo đặc trưng

**Yêu cầu:** viết hàm `them_dac_trung(d)` tạo các đặc trưng đã kiểm chứng ở bài 2.16 (tỉ lệ, khoảng cách tới LA/SF, log). Chạy ô A1 rồi áp dụng cho train. Dùng lại hàm cho test ở A5.

### Lời giải tham khảo A2

```python
def them_dac_trung(d):
    """Đặc trưng không 'học' từ dữ liệu → áp dụng an toàn cho cả train và test."""
    d = d.copy()
    d["phong_moi_ho"] = d["tong_phong"] / d["so_ho"]
    d["ti_le_phong_ngu"] = d["tong_phong_ngu"] / d["tong_phong"]
    d["nguoi_moi_ho"] = d["dan_so"] / d["so_ho"]
    km = lambda v1, k1, v2, k2: np.sqrt(((k1 - k2) * 111 * np.cos(np.radians(v1))) ** 2 + ((v1 - v2) * 111) ** 2)
    d["km_tp_lon"] = np.minimum(km(d["vi_do"], d["kinh_do"], 34.05, -118.24),
                                km(d["vi_do"], d["kinh_do"], 37.77, -122.42))
    for c in ["phong_moi_ho", "nguoi_moi_ho", "km_tp_lon", "thu_nhap"]:
        d["log_" + c] = np.log1p(d[c])
    return d

DAC_TRUNG = ["kinh_do", "vi_do", "tuoi_nha", "tong_phong", "tong_phong_ngu", "dan_so", "so_ho", "thu_nhap",
             "ti_le_phong_ngu", "log_phong_moi_ho", "log_nguoi_moi_ho", "log_km_tp_lon", "log_thu_nhap"]
train = them_dac_trung(train_raw)
Xtr, ytr = train[DAC_TRUNG], train["gia_nha"]
```

### A3. So sánh mô hình bằng cross-validation

Chạy A1–A2 trước. Nếu Colab thiếu LightGBM, cài trong một ô riêng rồi quay lại ô so sánh.

```python
%pip install lightgbm
```

**Yêu cầu:** so sánh ít nhất: mốc, Linear Regression (có chuẩn hóa), Random Forest, LightGBM. Dùng `KFold(5, shuffle=True, random_state=42)` và MAE.

### Lời giải tham khảo A3

```python
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
import lightgbm as lgb

cv = KFold(n_splits=5, shuffle=True, random_state=42)
ung_vien = {
    "Mốc (trung bình)": DummyRegressor(),
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "LightGBM": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, random_state=42, verbose=-1),
}
for ten, m in ung_vien.items():
    s = -cross_val_score(m, Xtr, ytr, cv=cv, scoring="neg_mean_absolute_error")
    print(f"{ten:<18}: MAE CV = {s.mean():5.1f} ± {s.std():.1f}")

# Fit mốc trên cùng train để chấm cùng test sau khi chọn mô hình.
moc_nha = DummyRegressor().fit(Xtr, ytr)
```

**Kết quả mẫu** (khoảng 1 phút):

```text
Mốc (trung bình)  : MAE CV =  78.5 ± 0.6
Linear Regression : MAE CV =  42.1 ± 0.8
Random Forest     : MAE CV =  29.4 ± 0.9
LightGBM          : MAE CV =  27.3 ± 0.7
```

LightGBM có MAE CV thấp nhất trong lần chạy mẫu, 27,3 nghìn USD so với 29,4 của Random Forest. Số sau dấu ± là độ lệch chuẩn giữa các fold. Dùng bảng này để chọn hướng tinh chỉnh trên train.

### A4. Tinh chỉnh

**Yêu cầu:** tinh chỉnh LightGBM bằng `RandomizedSearchCV` (20–30 lần thử). So với mặc định.

### Lời giải tham khảo A4

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint, uniform

pham_vi = {"learning_rate": loguniform(0.01, 0.2), "num_leaves": randint(15, 150),
           "min_child_samples": randint(5, 60), "subsample": uniform(0.6, 0.4),
           "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(1e-3, 10)}
rs = RandomizedSearchCV(lgb.LGBMRegressor(n_estimators=1000, subsample_freq=1, random_state=42, verbose=-1),
                        pham_vi, n_iter=25, cv=cv, scoring="neg_mean_absolute_error",
                        random_state=42, n_jobs=-1).fit(Xtr, ytr)
print({k: (float(round(v, 4)) if isinstance(v, float) else v) for k, v in rs.best_params_.items()})
print("MAE CV tốt nhất:", round(-rs.best_score_, 2))
```

**Kết quả mẫu** (scikit-learn 1.7.2, LightGBM 4.7.0):

```text
{'colsample_bytree': 0.8609, 'learning_rate': 0.0203, 'min_child_samples': 18, 'num_leaves': 117, 'reg_lambda': 0.0015, 'subsample': 0.8843}
MAE CV tốt nhất: 26.59
```

Trên cùng các fold, MAE giảm từ 27,3 xuống 26,59 nghìn USD. Mức giảm khoảng 0,7 nghìn USD. Cấu hình và thời gian chạy có thể dao động theo phiên bản LightGBM và số lõi. Chốt mô hình theo kết quả CV trước khi chạy A5.

### A5. Đánh giá trên test và phân tích lỗi

**Yêu cầu:**
1. Tính MAE, R², MAPE trên test (**một lần**).
2. Mô hình sai nhiều nhất ở **vùng nào** và **mức giá nào**? Có xu hướng đoán cao hay thấp?
3. Yếu tố nào quan trọng nhất (permutation importance)?

### Lời giải tham khảo A5

```python
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance

# Cấu hình đã chốt ở A4. Đến đây mới mở tệp test đã giữ riêng.
test_raw, so_loai_test = doc_du_lieu_nha("california_housing_test.csv")
print("Số khu đánh giá:", len(test_raw), "| Chạm trần:", so_loai_test)
test = them_dac_trung(test_raw)
Xte, yte = test[DAC_TRUNG], test["gia_nha"]
p = rs.predict(Xte)
mae_moc = mean_absolute_error(yte, moc_nha.predict(Xte))
print(f"MAE test của mốc: {mae_moc:.1f} nghìn USD")
print(f"TEST: MAE = {mean_absolute_error(yte, p):.1f} | R² = {r2_score(yte, p):.3f} | MAPE = {mean_absolute_percentage_error(yte, p):.1%}")
sai = np.abs(yte - p)
print("Trung vị sai số:", round(np.median(sai), 1), "| 10% tệ nhất sai trên:", round(np.percentile(sai, 90), 1))
```

**Kết quả mẫu:**

```text
Số khu đánh giá: 2875 | Chạm trần: 125
MAE test của mốc: 77.9 nghìn USD
TEST: MAE = 26.4 | R² = 0.820 | MAPE = 15.2%
Trung vị sai số: 16.3 | 10% tệ nhất sai trên: 61.4
```

Đối chiếu MAE test với MAE CV. Đọc kết quả trong phạm vi các khu dưới trần giá. Nếu phân tích lỗi gợi ý thay đổi mô hình, hãy kiểm chứng thay đổi trên train bằng CV và dùng một tập test mới cho lần đánh giá cuối tiếp theo.

```python
ket = test.assign(du_doan=p, sai=sai)
ket["nhom_km"] = pd.cut(ket["km_tp_lon"], [0, 25, 100, 1000], labels=["<25 km", "25-100 km", ">100 km"])
print(ket.groupby("nhom_km", observed=True).agg(
    so_khu=("sai", "size"), gia_tb=("gia_nha", "mean"), mae=("sai", "mean"),
    mape=("sai", lambda s: (s / ket.loc[s.index, "gia_nha"]).mean())).round(3))

ket["nhom_gia"] = pd.cut(ket["gia_nha"], [0, 100, 200, 300, 500], labels=["<100", "100-200", "200-300", "300-500"])
print(ket.groupby("nhom_gia", observed=True).agg(
    so_khu=("sai", "size"), mae=("sai", "mean"),
    lech=("du_doan", lambda s: (s - ket.loc[s.index, "gia_nha"]).mean())).round(1))   # lech > 0: đoán CAO hơn thật
```

**Kết quả mẫu:**

```text
so_khu   gia_tb     mae   mape
nhom_km
<25 km        806  221.789  28.074  0.131
25-100 km    1023  221.985  27.653  0.142
>100 km      1046  142.625  23.901  0.179
          so_khu   mae  lech
nhom_gia
<100         525  17.9  14.7
100-200     1220  20.1   7.8
200-300      708  28.2  -3.5
300-500      422  52.2 -36.9
```

**Phân tích lỗi:**
- **Vùng xa thành phố (>100 km):** sai số tuyệt đối nhỏ nhất (23,9 nghìn USD) nhưng sai số **tương đối** lớn nhất (17,9%), vì nhà ở đó rẻ.
- **Theo mức giá:** mô hình đoán **cao hơn** thật với nhà rẻ (+14,7 nghìn USD) và đoán **thấp hơn** thật rất nhiều với nhà đắt (−36,9 nghìn USD). Đây là hiện tượng **"kéo về trung bình"**: khi không chắc chắn, mô hình có xu hướng đoán gần mức trung bình. Với nhà 300–500 nghìn USD, sai số trung bình **52.200 USD**: môi giới cần đặc biệt cẩn thận ở phân khúc cao cấp.

```python
pi = permutation_importance(rs.best_estimator_, Xte, yte, scoring="neg_mean_absolute_error",
                            n_repeats=5, random_state=42, n_jobs=-1)
print(pd.Series(pi.importances_mean, index=DAC_TRUNG).sort_values(ascending=False).head(6).round(1))
```

**Kết quả mẫu:**

```text
vi_do               41.9
kinh_do             39.8
log_km_tp_lon       21.7
thu_nhap            15.9
log_nguoi_moi_ho    11.3
log_phong_moi_ho     3.6
dtype: float64
```

Xáo trộn vĩ độ → MAE tăng thêm khoảng 42 nghìn USD. **Vị trí** là yếu tố số 1 (vĩ độ, kinh độ, khoảng cách tới thành phố lớn), rồi đến **thu nhập**. (Thu nhập có 2 cột: `thu_nhap` và `log_thu_nhap` gần như trùng thông tin, nên permutation importance của từng cột bị "chia nhỏ", bài 2.10.)

### A6. Đóng gói mô hình

**Yêu cầu:** tạo một pipeline nhận **dữ liệu thô** (8 cột đầu vào) và trả về giá dự đoán. Lưu bằng joblib.

### Lời giải tham khảo A6

```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def tao_dac_trung(d):
    """Bước 'không học': tạo đặc trưng và chọn đúng các cột mô hình cần."""
    return them_dac_trung(d)[DAC_TRUNG]

mo_hinh_nha = Pipeline([("dac_trung", FunctionTransformer(tao_dac_trung)),   # bọc hàm thành một bước pipeline
                        ("lgbm", rs.best_estimator_)])
mau = test_raw.drop(columns="gia_nha").iloc[:2]        # dữ liệu THÔ, như người dùng nhập vào
print(mo_hinh_nha.predict(mau).round(1), test_raw["gia_nha"].iloc[:2].values)
joblib.dump(mo_hinh_nha, "mo_hinh_gia_nha.joblib")
```

**Kết quả mẫu:**

```text
[410.5 191.3] [344.7 176.5]
```

> ⚠️ File joblib lưu hàm `tao_dac_trung` theo **tên**, không lưu nội dung hàm. Khi tải lại ở chương trình khác, hàm (và `them_dac_trung`, `DAC_TRUNG`) phải được định nghĩa hoặc import trước. Ở Phần C, ta sẽ đặt chúng trong một file `.py` riêng. Đây cũng là lý do **không dùng `lambda`** trong pipeline cần lưu.

---

## PHẦN B: CHẤM ĐIỂM TÍN DỤNG

### B1. Chuẩn bị, chia dữ liệu, dựng tiền xử lý

**Yêu cầu:** tải dữ liệu, tạo y (1 = vỡ nợ), chia 80/20 **có stratify**, dựng `ColumnTransformer` cho cột số và cột chữ.

**Gợi ý:** bài 2.17 mục 3.

### Lời giải tham khảo B1

```python
from sklearn.datasets import fetch_openml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

credit = fetch_openml("credit-g", version=1, as_frame=True).frame
X = credit.drop(columns="class")
y = (credit["class"] == "bad").astype(int)
Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

cot_so = X.select_dtypes("number").columns.tolist()
cot_chu = X.select_dtypes("category").columns.tolist()
tien_xu_ly = ColumnTransformer([
    ("so", Pipeline([("dien", SimpleImputer(strategy="median")), ("chuan_hoa", StandardScaler())]), cot_so),
    ("chu", Pipeline([("dien", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cot_chu),
])
```

### B2. So sánh mô hình

**Yêu cầu:** so sánh ít nhất 3 mô hình bằng AUC với `StratifiedKFold(5, shuffle=True, random_state=42)`. Thử thêm Logistic Regression với regularization mạnh hơn (C = 0,1).

### Lời giải tham khảo B2

```python
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

cv_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ung_vien_c = {
    "Logistic (C=1)":   Pipeline([("tx", tien_xu_ly), ("mh", LogisticRegression(max_iter=2000))]),
    "Logistic (C=0.1)": Pipeline([("tx", tien_xu_ly), ("mh", LogisticRegression(C=0.1, max_iter=2000))]),
    "Random Forest":    Pipeline([("tx", tien_xu_ly), ("mh", RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                                                                    random_state=42, n_jobs=-1))]),
    "LightGBM":         lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1),
}
for ten, m in ung_vien_c.items():
    s = cross_val_score(m, Xtr_c, ytr_c, cv=cv_c, scoring="roc_auc")
    print(f"{ten:<17}: AUC CV = {s.mean():.3f} ± {s.std():.3f}")
```

**Kết quả mẫu:**

```text
Logistic (C=1)   : AUC CV = 0.771 ± 0.053
Logistic (C=0.1) : AUC CV = 0.784 ± 0.050
Random Forest    : AUC CV = 0.794 ± 0.040
LightGBM         : AUC CV = 0.783 ± 0.034
```

- Regularization mạnh hơn giúp Logistic tăng từ 0,771 lên 0,784 (bài 2.17 đã thấy Logistic C=1 hơi overfit).
- Random Forest cao nhất (0,794). Chênh lệch giữa các mô hình nhỏ hơn độ dao động: **chưa thể khẳng định** chắc chắn. Chọn Random Forest vì vừa cao nhất vừa ổn định. Logistic (C = 0,1) là lựa chọn thay thế tốt nếu ngân hàng cần **giải thích từng hệ số**.

### B3. Chọn ngưỡng theo chi phí (trên train, bằng CV)

**Yêu cầu:** chi phí = 5 × FN + 1 × FP. Tìm ngưỡng làm chi phí nhỏ nhất, **không dùng tập test**.

**Gợi ý:** `cross_val_predict(..., method="predict_proba")` cho xác suất "như trên dữ liệu mới" của **mọi** khách trong train: mỗi khách được dự đoán bởi mô hình chưa từng thấy họ.

### Lời giải tham khảo B3

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix

chon = ung_vien_c["Random Forest"]
p_cv = cross_val_predict(chon, Xtr_c, ytr_c, cv=cv_c, method="predict_proba")[:, 1]
nguong_list = np.round(np.arange(0.05, 0.80, 0.05), 2)
chi_phi = []
for t in nguong_list:
    tn, fp, fn, tp = confusion_matrix(ytr_c, (p_cv >= t).astype(int)).ravel()
    chi_phi.append(5 * fn + fp)
bang = pd.DataFrame({"nguong": nguong_list, "chi_phi_cv": chi_phi})
print(bang.T.to_string())
nguong_tot = float(bang.loc[bang["chi_phi_cv"].idxmin(), "nguong"])
print("Ngưỡng tốt nhất:", nguong_tot)
```

**Kết quả mẫu:**

```text
                0      1       2      3       4      5       6      7       8      9       10      11       12      13       14
nguong        0.05    0.1    0.15    0.2    0.25    0.3    0.35    0.4    0.45    0.5    0.55     0.6     0.65     0.7     0.75
chi_phi_cv  542.00  481.0  423.00  429.0  407.00  468.0  516.00  608.0  758.00  822.0  994.00  1093.0  1158.00  1191.0  1195.00
Ngưỡng tốt nhất: 0.25
```

Chi phí thấp nhất ở ngưỡng **0,25** (407), gần một nửa so với ngưỡng mặc định 0,5 (822).

### B4. Đánh giá trên test

**Yêu cầu:** huấn luyện mô hình cuối trên toàn bộ train, đánh giá trên test với ngưỡng 0,5 và ngưỡng đã chọn. So sánh với hai chiến lược "ngây thơ": **cho vay tất cả** và **từ chối tất cả**.

### Lời giải tham khảo B4

```python
from sklearn.metrics import roc_auc_score, recall_score, precision_score

chon.fit(Xtr_c, ytr_c)
pt = chon.predict_proba(Xte_c)[:, 1]
print("AUC test:", round(roc_auc_score(yte_c, pt), 3))
for t in [0.5, nguong_tot]:
    d = (pt >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte_c, d).ravel()
    print(f"Ngưỡng {t}: TP={tp} FP={fp} FN={fn} TN={tn} | Recall={recall_score(yte_c, d):.2f}"
          f" Precision={precision_score(yte_c, d):.2f} | Chi phí={5 * fn + fp} | Từ chối {d.mean():.0%}")
print("Cho vay tất cả: chi phí", 5 * yte_c.sum())                 # mọi khách xấu đều lọt
print("Từ chối tất cả: chi phí", (yte_c == 0).sum())              # mọi khách tốt đều bị từ chối
```

**Kết quả mẫu:**

```text
AUC test: 0.801
Ngưỡng 0.5: TP=24 FP=10 FN=36 TN=130 | Recall=0.40 Precision=0.71 | Chi phí=190 | Từ chối 17%
Ngưỡng 0.25: TP=52 FP=64 FN=8 TN=76 | Recall=0.87 Precision=0.45 | Chi phí=104 | Từ chối 58%
Cho vay tất cả: chi phí 300
Từ chối tất cả: chi phí 140
```

**Diễn giải trung thực, phần quan trọng nhất của dự án:**

| Chiến lược | Chi phí | Nhận xét |
|---|---|---|
| Cho vay tất cả | 300 | Tệ nhất |
| Mô hình, ngưỡng 0,5 | 190 | **Còn tệ hơn từ chối tất cả!** |
| Từ chối tất cả | 140 | Không kinh doanh được gì |
| **Mô hình, ngưỡng 0,25** | **104** | Tốt nhất: giảm 65% so với cho vay tất cả |

- Với ngưỡng mặc định, mô hình **thua cả chiến lược "đóng cửa"**. Đây là bằng chứng rõ nhất cho bài 2.5: ngưỡng phải theo chi phí.
- Với ngưỡng 0,25: bắt được **87%** khách xấu, nhưng **từ chối 58%** số hồ sơ, trong đó 64 / 140 khách tốt (46%) bị từ chối oan.
- **Giới hạn của ma trận chi phí:** nó chưa tính **lợi nhuận** từ khách tốt được cho vay, cũng chưa tính khách bị từ chối sẽ sang ngân hàng khác. Một ngân hàng thật sẽ không chấp nhận từ chối 58% hồ sơ. **Đề xuất:** dùng 3 vùng thay vì 2: điểm thấp → duyệt tự động; điểm cao → từ chối; vùng giữa → **chuyển nhân viên thẩm định**. Mô hình hỗ trợ con người, không thay thế.

### B5. Giải thích mô hình

**Yêu cầu:** dùng permutation importance (AUC) trên test, lấy 6 yếu tố quan trọng nhất.

### Lời giải tham khảo B5

```python
pi_c = permutation_importance(chon, Xte_c, yte_c, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1)
print(pd.Series(pi_c.importances_mean, index=X.columns).sort_values(ascending=False).head(6).round(3))
```

**Kết quả mẫu:**

```text
checking_status    0.134
credit_history     0.020
duration           0.019
credit_amount      0.019
purpose            0.012
age                0.011
dtype: float64
```

Vì permutation importance áp dụng trên **dữ liệu thô** đưa vào pipeline, mỗi cột chữ được đo **trọn vẹn** (không bị chia nhỏ thành nhiều cột one-hot như ở bài 2.10). **Tình trạng tài khoản thanh toán** áp đảo (AUC giảm 0,134 khi xáo trộn), sau đó là lịch sử tín dụng, thời hạn vay, số tiền vay.

> ⚠️ **Lưu ý đạo đức:** dữ liệu có cột `personal_status` (gộp giới tính và tình trạng hôn nhân) và `foreign_worker` (lao động nước ngoài). Dùng chúng để từ chối cho vay có thể là **phân biệt đối xử** và vi phạm pháp luật ở nhiều nước. Bài tập mở rộng: bỏ hai cột này, đo lại AUC và chi phí. Nếu mô hình gần như không kém đi, **không có lý do gì** để giữ chúng.

### B6. Đóng gói

```python
joblib.dump({"mo_hinh": chon, "nguong": nguong_tot}, "mo_hinh_tin_dung.joblib")   # lưu cả ngưỡng!
kh = Xte_c.iloc[[0, 1]]
print(chon.predict_proba(kh)[:, 1].round(3), yte_c.iloc[:2].values)
```

**Kết quả mẫu:**

```text
[0.272 0.277] [0 0]
```

Hai khách này có điểm rủi ro 0,27–0,28, **vượt** ngưỡng 0,25 → bị từ chối, dù thật ra cả hai đều là khách tốt (nhãn 0). Đây chính là "vùng xám" nên chuyển nhân viên thẩm định.

---

## 5. Báo cáo mẫu (dán vào Notion)

```text
BÁO CÁO PROJECT 1

━━━━ A. CÔNG CỤ ƯỚC GIÁ NHÀ ━━━━
TÓM TẮT: LightGBM ước giá nhà theo khu vực, sai số tuyệt đối trung bình 26.400 USD
trên các khu dưới trần giá trong tập test.

KẾT QUẢ (2.875 khu trong tệp test giữ riêng, 125 khu chạm trần bị loại):
- MAE 26,4 nghìn USD | R² 0,820 | MAPE 15,2%
- So với mốc "đoán giá trung bình" trên cùng test: MAE giảm 66% (77,9 → 26,4)
- Sai số trung vị 16.300 USD. 10% khu có sai số lớn nhất vượt khoảng 61.400 USD.

KHI NÀO CẦN CẨN THẬN:
- Nhà trên 300.000 USD: mô hình thường đoán THẤP hơn thật khoảng 36.900 USD
- Nhà dưới 100.000 USD: thường đoán CAO hơn thật khoảng 14.700 USD
- KHÔNG dùng cho khu trên 500.000 USD (dữ liệu huấn luyện không có)
- Dữ liệu năm 1990: cần huấn luyện lại với dữ liệu mới trước khi dùng thật

YẾU TỐ ẢNH HƯỞNG: vị trí (vĩ độ, kinh độ, khoảng cách tới LA/SF) > thu nhập khu vực
> mật độ người mỗi hộ

━━━━ B. CHẤM ĐIỂM TÍN DỤNG ━━━━
TÓM TẮT: Mô hình Random Forest với ngưỡng 0,25 giảm 65% thiệt hại so với cho vay
tất cả, bắt được 87% khách rủi ro.

KẾT QUẢ (tập test, 200 hồ sơ): AUC 0,801
- Ngưỡng 0,25: chi phí 104 (cho vay tất cả: 300; từ chối tất cả: 140)
- Đánh đổi: từ chối 58% hồ sơ, trong đó 46% khách tốt bị từ chối oan

ĐỀ XUẤT: 3 vùng điểm: duyệt tự động / thẩm định thủ công / từ chối.
Cân nhắc lợi nhuận từ khách tốt khi chốt ngưỡng cuối cùng.

YẾU TỐ CHÍNH: tình trạng tài khoản thanh toán > lịch sử tín dụng > thời hạn vay
> số tiền vay.

GIỚI HẠN: chỉ 1.000 hồ sơ (dữ liệu Đức thập niên 1990); kết quả dao động
±0,04 AUC giữa các lần chia; cần kiểm tra công bằng với các cột giới tính,
quốc tịch trước khi dùng.
```

---

## 6. Mô phỏng phỏng vấn: bảo vệ dự án 🎤

Luyện trả lời thành tiếng, mỗi câu dưới 1 phút.

1. *"Vì sao em bỏ 814 khu có giá 500.001? Như vậy có phải 'làm đẹp' số liệu không?"*
2. *"MAE test 26,4 thấp hơn MAE CV 26,59. Có phải em đã chỉnh mô hình dựa trên tập test?"*
3. *"Mô hình tín dụng của em từ chối 58% khách. Em có thật sự khuyên ngân hàng dùng nó không?"*
4. *"Nếu chỉ được chọn một: AUC hay chi phí, em báo cáo cái nào cho giám đốc?"*
5. *"Làm sao em biết mô hình không phân biệt đối xử với người nước ngoài?"*

### Gợi ý trả lời

> Mẹo Notion: chọn tiêu đề "Gợi ý trả lời" → `Turn into → Toggle heading 3`.

1. "Giá 500.001 là giá bị chặn trần, giá thật không biết. Giữ lại thì mô hình học sai rằng giá không vượt 500.001. Em đã bỏ và **ghi rõ giới hạn**: mô hình không dùng cho nhà trên 500.000 USD. Không ẩn giấu, mà thu hẹp phạm vi một cách minh bạch."
2. "Em khóa tệp test ở bài 1.12 và chỉ mở sau khi đã chốt bằng CV. MAE là 26,59 trên các fold và 26,4 trên tập test. Hai phép đo dùng các mẫu đánh giá khác nhau và mô hình cuối được fit trên toàn bộ train. Em kiểm tra nhật ký chọn cấu hình để xác nhận test được giữ riêng."
3. "Không dùng nguyên trạng. Ma trận chi phí 5:1 chưa tính lợi nhuận từ khách tốt. Em đề xuất chia 3 vùng điểm, vùng giữa chuyển thẩm định viên, và tính lại ngưỡng khi có số liệu lợi nhuận thật."
4. "Chi phí, vì nó nói bằng ngôn ngữ của giám đốc: tiền. AUC dùng nội bộ để so sánh mô hình trước khi chọn ngưỡng."
5. "Em chưa thể khẳng định. Cần đo các chỉ số theo từng nhóm (tỉ lệ từ chối, recall theo nhóm người nước ngoài/bản địa), thử bỏ các cột nhạy cảm và xem kết quả thay đổi thế nào. Đó là bước bắt buộc trước khi triển khai."

---

## 7. Đưa lên portfolio

1. Một repo GitHub `project-1-ml-co-dien` gồm: 2 notebook (A, B), file `README.md` (tóm tắt từ báo cáo mục 5, kèm 2–3 biểu đồ), file `requirements.txt` (bài 0.2).
2. README nên trả lời được trong 30 giây: **bài toán gì, dữ liệu gì, kết quả bao nhiêu so với mốc, giới hạn gì**.
3. Không đưa file dữ liệu lớn hay file `.joblib` lên Git (bài 0.2, `.gitignore`).

---

## 8. Flashcard tổng kết Giai đoạn 2

| Mặt trước | Mặt sau |
|---|---|
| Quy trình chuẩn một dự án ML? | Chia test → đặc trưng → pipeline → so sánh bằng CV → tinh chỉnh → test 1 lần → đóng gói. |
| Mô hình mạnh nhất cho dữ liệu bảng thường là? | Gradient Boosting (LightGBM/XGBoost). |
| Khi nào ưu tiên Logistic/Linear Regression? | Dữ liệu ít, cần giải thích từng hệ số. |
| Chọn ngưỡng phân loại dựa vào gì? | Chi phí thật của từng loại lỗi, tính bằng CV trên train. |
| `cross_val_predict` dùng để làm gì? | Lấy dự đoán "như dữ liệu mới" cho mọi mẫu train, ví dụ để chọn ngưỡng. |
| Phân tích lỗi để làm gì? | Biết mô hình sai ở đâu, cảnh báo người dùng, tìm hướng cải thiện. |
| Hiện tượng "kéo về trung bình"? | Mô hình đoán cao giá trị thấp, đoán thấp giá trị cao. |
| Một báo cáo ML tốt phải có gì? | Kết quả so với mốc, diễn giải bằng lời, giới hạn, đề xuất. |
| Vì sao không dùng lambda trong pipeline cần lưu? | joblib/pickle không lưu được lambda. |
| Kiểm tra công bằng của mô hình thế nào? | Đo chỉ số theo từng nhóm nhạy cảm; thử bỏ cột nhạy cảm. |

---

## 🎉 Hoàn thành Giai đoạn 2!

Bạn đã đi qua toàn bộ "hộp đồ nghề" ML cổ điển: hồi quy, phân loại, phân cụm, giảm chiều; từ Linear Regression đến LightGBM; và quan trọng hơn: **quy trình làm ML đúng cách**. Đây là nền móng cho mọi thứ phía sau.

**Giai đoạn tiếp theo:** Giai đoạn 3 – Deep Learning nền tảng. **Bài tiếp theo:** 3.1 – Perceptron: nơ-ron nhân tạo đầu tiên.
