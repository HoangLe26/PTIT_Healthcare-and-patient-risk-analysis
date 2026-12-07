# BÁO CÁO PHẦN 3, 4, 5 — CATBOOST, THIẾT KẾ THỰC NGHIỆM VÀ KẾT QUẢ SO SÁNH

*(Bám sát cấu trúc `NoiDungBaoCao.md` — Phần 3 chỉ trình bày phần CatBoost do Khải thực hiện; bỏ qua Phần 1, 2, 6, 7.)*

---

## Phần 3. Phương pháp học máy — CatBoost (Phần thực hiện của Khải)

### 3.1. Mô hình tạo dự đoán bằng cách nào?
**CatBoost** (*Categorical Boosting*) là thuật toán học máy tăng cường độ dốc (*Gradient Boosting*) xây dựng tuần tự một tập hợp cây quyết định. Khác với cây quyết định thông thường, CatBoost sử dụng **cây quyết định đối xứng (*Oblivious Trees*)**, trong đó mọi nút trên cùng một tầng sử dụng chung một cặp điều kiện *(đặc trưng, ngưỡng cắt)*. Cấu trúc đối xứng giúp cây đóng vai trò như một bộ điều chuẩn tự nhiên, hạn chế quá khớp và tăng tốc suy luận.

Trong bài toán phân loại nhị phân, mô hình khởi tạo điểm dự đoán ban đầu rồi cộng dồn phần dư (log-odds) từ $M$ cây quyết định học nối tiếp để cực tiểu hóa hàm mất mát Log-loss:

$$\hat{p}(y = 1 \mid \mathbf{x}) = \sigma\!\left(F_0 + \eta \sum_{m=1}^{M} h_m(\mathbf{x})\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

trong đó $\eta$ là tốc độ học (`learning_rate`) và $h_m(\mathbf{x})$ là giá trị lá của cây thứ $m$. Với các biến phân loại có nhiều hạng mục (như mã bệnh ICD-9 `diag_1`, `diag_2`, `diag_3` trên Diabetes), CatBoost không cần mã hóa One-Hot mà áp dụng **Ordered Target Statistics** — tính thống kê mục tiêu theo thứ tự hoán vị ngẫu nhiên để chuyển hạng mục sang giá trị số mà vẫn kiểm soát rò rỉ nhãn (*target leakage*).

### 3.2. Dữ liệu cần được xử lý ra sao?
Pipeline tiền xử lý cho CatBoost (`benchmark/data_loader.py` và `algorithm/CatBoost/pipeline.py`) tuân thủ chặt chẽ nguyên tắc không rò rỉ dữ liệu:
* **Đọc dữ liệu chuẩn:** Đọc CSV với `keep_default_na=False, na_values=[""]` nhằm bảo toàn giá trị chuỗi `'None'` mang ý nghĩa *"chưa làm xét nghiệm"* ở hai biến `A1Cresult` và `max_glu_serum` của Diabetes (tránh để pandas biến thành giá trị thiếu).
* **Biến số (5 biến ở Cleveland, 8 biến ở Diabetes):** Không cần chuẩn hóa khoảng giá trị vì cây quyết định bất biến với phép biến đổi đơn điệu. Giá trị thiếu (nếu có) được điền bằng **trung vị (`median`) học độc lập trên tập huấn luyện của từng fold** (`fit_preprocessor`), sau đó mới áp dụng sang tập kiểm định và tập test (`transform_features`).
* **Biến phân loại (8 biến ở Cleveland, 36 biến ở Diabetes):** Mã hóa riêng giá trị thiếu/rỗng thành chuỗi `'__missing__'`, ép kiểu chuỗi và truyền thẳng vào tham số `cat_features` của `catboost.Pool`.

### 3.3. Nhóm đã thử và chọn tham số nào?
Mô hình sử dụng xác suất gốc và trọng số lớp mặc định. Trên mỗi dataset, nhóm thử lưới siêu tham số gồm độ sâu cây (`depth`), tốc độ học (`learning_rate`) và hệ số điều chuẩn $L_2$ tại lá (`l2_leaf_reg`), chọn cấu hình có chỉ số chính trung bình qua các fold CV cao nhất. Khi bằng điểm (chênh lệch $\le 10^{-5}$), quy tắc hòa điểm ưu tiên `depth` nhỏ hơn (cây nông hơn), sau đó ưu tiên `l2_leaf_reg` lớn hơn.

* **Trong CV:** Áp dụng dừng sớm (*early stopping*) theo validation fold (`iterations = 300, early_stopping_rounds = 30` trên Cleveland; `iterations = 250, early_stopping_rounds = 25` trên Diabetes).
* **Khi refit mô hình cuối trên toàn bộ tập `fit`:** Cố định `iterations = 300`, `random_seed = 42` và **không dùng early stopping** để tận dụng 100% mẫu `fit` mà không chạm vào tập `threshold` hay `calibration`.

**Bảng chọn siêu tham số bằng Cross-Validation:**

| Dataset | Lưới tham số đã thử | Cấu hình được chọn | Điểm Train TB | Điểm CV TB ± SD | Thời gian chạy |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Cleveland** *(5-fold Stratified, ROC-AUC)* | `depth ∈ {4, 6}`, `lr ∈ {0.03, 0.1}`, `l2 ∈ {1, 5}` *(8 cấu hình)* | **`CatBoost_d6_lr0.1_l2_5`** | `0,9967` | **`0,9129 ± 0,0252`** | `91,21s` |
| **Diabetes** *(3-fold Group, AP)* | `depth ∈ {4, 6}`, `lr ∈ {0.05, 0.1}`, `l2 = 3` *(4 cấu hình)* | **`CatBoost_d6_lr0.1_l2_3`** | `0,3053` | **`0,2247 ± 0,0069`** | `250,66s` |

*Ghi nhận ảnh hưởng của số vòng refit:* Trên tập Cleveland nhỏ (169 mẫu `fit`), chạy đủ 300 vòng với `depth = 6, lr = 0.1` làm mô hình đạt Train ROC-AUC `0,9967` và đẩy xác suất dự đoán về sát hai biên `0` và `1` (overconfident), kéo ngưỡng $F_2$ xuống thấp (`0,0092`) dù thứ hạng phân biệt vẫn tốt (ROC-AUC Test `0,9329`). Trên tập Diabetes lớn (59.372 mẫu `fit`), 300 vòng hội tụ ổn định và cho xác suất hiệu chuẩn tốt nhất trong ba mô hình (`Brier Score = 0,0971`).

### 3.4. Đoạn code cốt lõi khai báo và huấn luyện CatBoost
Trích từ [`algorithm/CatBoost/pipeline.py`](../algorithm/CatBoost/pipeline.py):

```python
from catboost import CatBoostClassifier, Pool

# 1. Học trung vị chỉ trên tập huấn luyện của fold (chống leakage)
medians_fold = fit_preprocessor(df_tr, feature_cols, cat_cols)
X_tr = transform_features(df_tr, feature_cols, cat_cols, medians_fold)
X_va = transform_features(df_va, feature_cols, cat_cols, medians_fold)

train_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
val_pool = Pool(X_va, y_va, cat_features=cat_cols)

# 2. Huấn luyện CatBoost với dừng sớm trên validation fold
model = CatBoostClassifier(
    iterations=250,
    depth=params["depth"],
    learning_rate=params["learning_rate"],
    l2_leaf_reg=params["l2_leaf_reg"],
    random_seed=42,
    verbose=False,
)
model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=25, verbose=False)
val_probs = model.predict_proba(val_pool)[:, 1]

# 3. Refit cấu hình tối ưu trên toàn bộ tập fit (iterations=300, không early stopping)
final_model = CatBoostClassifier(
    iterations=300,
    depth=best_params["depth"],
    learning_rate=best_params["learning_rate"],
    l2_leaf_reg=best_params["l2_leaf_reg"],
    random_seed=42,
    verbose=False,
)
final_model.fit(Pool(X_fit, y_fit, cat_features=cat_cols), verbose=False)
```

---

## Phần 4. Thiết kế thực nghiệm và tiêu chí đánh giá

### 4.1. Phân chia 4 tập độc lập và chống rò rỉ dữ liệu
Để tránh rò rỉ dữ liệu (*data leakage*) giữa bước chọn siêu tham số, chọn ngưỡng quyết định và đánh giá cuối, cả hai bộ dữ liệu được khóa sẵn trong `data/splits/heart.json` và `data/splits/readmission.json` thành **4 phần hoàn toàn độc lập**, mỗi phần đảm nhiệm đúng một mục đích duy nhất:

| Tập con | Cleveland (mẫu / dương tính) | Diabetes (lượt / bệnh nhân / dương tính) | Mục đích duy nhất |
| :--- | :---: | :---: | :--- |
| **`fit`** | `169` (`78` – 46,15%) | `59.372` / `42.013 BN` (`6.649` – 11,20%) | Chạy Cross-Validation chọn siêu tham số và refit mô hình cuối. |
| **`threshold`** | `37` (`17` – 45,95%) | `9.854` / `6.999 BN` (`1.152` – 11,69%) | Chọn ngưỡng cắt $t^*$ tối đa hóa $F_2$ để đổi xác suất thành nhãn `0/1`. |
| **`calibration`** | `36` (`16` – 44,44%) | `10.083` / `7.024 BN` (`1.194` – 11,84%) | Hiệu chuẩn ngưỡng sai lệch $q$ cho Split Conformal Prediction. |
| **`test`** | `61` (`28` – 45,90%) | `20.031` / `13.951 BN` (`2.319` – 11,58%) | Khóa kín trong quá trình phát triển; chỉ đánh giá đúng 1 lần cuối cùng. |

* **Cross-Validation dùng chung cho cả 3 thuật toán:** Trong tập `fit`, nhóm khóa chung danh sách fold tại `data/splits/heart_cv.csv` (**5-fold Stratified**, seed 42) và `data/splits/readmission_cv.csv` (**3-fold Stratified Group theo `patient_nbr`**, seed 42).
* **Tách theo bệnh nhân trên Diabetes:** Một bệnh nhân đái tháo đường có thể có nhiều lượt nằm viện khác nhau. Nếu chia ngẫu nhiên theo dòng, thông tin cá nhân của cùng bệnh nhân sẽ lọt từ train sang validation/test làm điểm số bị ảo. Do đó, mọi phép chia giữa 4 tập và giữa các fold CV đều được nhóm theo `patient_nbr` và kiểm tra bằng lệnh `assert` bảo đảm **giao tập ID bệnh nhân giữa mọi cặp tập bằng rỗng**.
* **Kiểm tra đồng bộ mẫu đánh giá:** Trước khi tổng hợp bảng so sánh, hệ thống `benchmark/run_benchmark.py` (`verify_sample_alignment`) và `algorithm/KNN/artifacts/test_alignment.csv` xác minh `sample_id` và `y_true` khớp **100%** giữa KNN, Logistic Regression và CatBoost trên đủ `61/61` hồ sơ Cleveland và `20.031/20.031` lượt Diabetes (`0` sai lệch).

### 4.2. Tiêu chí đánh giá mô hình và lý do chọn ngưỡng $F_2$
Nhóm tách bạch **chỉ số xếp hạng trên xác suất** (độc lập ngưỡng) và **chỉ số phân loại sau ngưỡng** (phụ thuộc ngưỡng):

1. **ROC-AUC (Chỉ số chính trên Cleveland):** Tập Cleveland tương đối cân bằng (45,90% dương tính). ROC-AUC đo xác suất mô hình gán điểm rủi ro cho một ca bệnh tim cao hơn một ca không bệnh khi chọn ngẫu nhiên, phản ánh trực tiếp năng lực phân biệt tổng thể.
2. **Average Precision – AP (Chỉ số chính trên Diabetes):** Tập Diabetes mất cân bằng mạnh (chỉ 11,58% lượt tái nhập viện `<30` ngày). Trong bối cảnh lớp dương ít gặp, ROC-AUC có thể tỏ ra lạc quan vì số lượng âm tính đúng (`TN`) rất lớn; ngược lại, **AP** (diện tích dưới đường cong Precision–Recall) tập trung đánh giá độ chính xác khi tìm kiếm đúng nhóm bệnh nhân hiếm có nguy cơ tái nhập viện, với mốc ngẫu nhiên bằng tỷ lệ dương nền (`0,1158`).
3. **Ngưỡng quyết định tối ưu $F_2$ trên tập `threshold`:** Ngưỡng mặc định `0,5` gây bỏ sót nặng ca bệnh trên dữ liệu lệch (trên Diabetes hầu hết xác suất dự đoán đều dưới `0,3`). Trong sàng lọc y tế, bỏ sót bệnh nhân có nguy cơ (**False Negative – FN**) gây rủi ro cao hơn báo động nhầm (**False Positive – FP**). Vì vậy, nhóm chọn ngưỡng $t^*$ trên tập `threshold` để tối đa hóa độ đo **$F_2$** (đặt trọng số cho Recall gấp đôi Precision):

$$F_2 = (1 + 2^2)\,\frac{\text{Precision} \times \text{Recall}}{2^2 \times \text{Precision} + \text{Recall}} = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}$$

* **Quy tắc dự đoán & hòa điểm:** Dự đoán dương tính ($\hat{y} = 1$) khi $P(y=1) \ge t^*$. Quét toàn bộ các giá trị xác suất phân biệt trên `threshold`; nếu nhiều ngưỡng cùng đạt $F_2$ lớn nhất (sai khác $\le 10^{-9}$), thuật toán **chọn ngưỡng cao hơn** nhằm hạn chế các ca báo động giả (FP) không cần thiết.
* **Các chỉ số báo cáo kèm theo:** Ma trận nhầm lẫn (`TP, FP, TN, FN`), Recall/Sensitivity ($\frac{TP}{TP+FN}$), Precision ($\frac{TP}{TP+FP}$), Specificity ($\frac{TN}{TN+FP}$), Brier Score (đánh giá chất lượng hiệu chuẩn xác suất) và Tỷ lệ gắn cờ ($\frac{TP+FP}{N}$).

### 4.3. Đoạn code cốt lõi chọn ngưỡng tối ưu $F_2$ trên tập `threshold`
Trích từ [`benchmark/thresholds.py`](../benchmark/thresholds.py):

```python
import numpy as np

def find_optimal_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Tối đa hóa F2 trên tập threshold; hòa điểm chọn ngưỡng cao hơn."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    best_threshold, best_f2 = 0.5, -1.0
    for thresh in np.sort(np.unique(y_prob)):
        y_pred = (y_prob >= thresh).astype(int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        denom = 5 * tp + 4 * fn + fp
        f2 = (5.0 * tp / denom) if denom > 0 else 0.0

        # Chọn ngưỡng có F2 cao hơn; nếu hòa điểm (<= 1e-9), chọn ngưỡng cao hơn
        if f2 > best_f2 + 1e-9 or (abs(f2 - best_f2) <= 1e-9 and thresh > best_threshold):
            best_f2 = f2
            best_threshold = float(thresh)

    return {"best_threshold": best_threshold, "best_f2": float(best_f2)}
```

---

## Phần 5. Kết quả, so sánh và phân tích lỗi

Toàn bộ kết quả dưới đây được tổng hợp tự động bằng lệnh `python -m benchmark.run_benchmark` từ các file dự đoán test đã khóa của cả ba thành viên và lưu tại [`benchmark/results/`](../benchmark/results).

### 5.1. Dataset A — Cleveland Heart Disease ($N_{\text{test}} = 61$: 28 dương / 33 âm)

| Mô hình | ROC-AUC *(Chính)* | AP | Ngưỡng $F_2$ | $F_2$ | Recall | Specificity | Precision | Brier | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(L2, C=0,1)* | **0,9578** | **0,9527** | `0,1632` | **0,9032** | `100%` *(28/28)* | **54,55%** *(18/33)* | **65,12%** *(28/43)* | **0,0887** | 28 | **15** | **18** | **0** |
| **KNN** *(k=31, distance)* | `0,9459` | `0,9361` | `0,1533` | `0,8750` | `100%` *(28/28)* | `39,39%` *(13/33)* | `58,33%` *(28/48)* | `0,1046` | 28 | 20 | 13 | **0** |
| **CatBoost** *(d=6, lr=0,1, l2=5)* | `0,9329` | `0,9268` | `0,0092` | `0,8589` | `100%` *(28/28)* | `30,30%` *(10/33)* | `54,90%` *(28/51)* | `0,1103` | 28 | 23 | 10 | **0** |

**Nhận xét và đánh đổi bỏ sót – báo nhầm trên Cleveland:**
* **Xếp hạng mô hình:** **Logistic Regression** xếp hạng tốt nhất toàn diện trên tập dữ liệu nhỏ (ROC-AUC `0,9578`, Brier `0,0887`), kế tiếp là **KNN** (`0,9459`) và **CatBoost** (`0,9329`). Với chỉ 169 mẫu `fit` và 13 đặc trưng, mô hình tuyến tính có điều chuẩn $L_2$ có phương sai thấp hơn nên khái quát hóa tốt hơn cây boosting sâu 6 tầng.
* **Bỏ sót (FN) so với báo nhầm (FP):** Tại ngưỡng tối ưu $F_2$, **cả ba mô hình đều không bỏ sót bất kỳ ca bệnh tim nào (`FN = 0/28`, Recall = 100%)**. Tuy nhiên, để đạt độ nhạy tuyệt đối này, **Logistic Regression** trả giá thấp nhất với chỉ **15 ca báo nhầm** (gắn cờ 43/61 hồ sơ), trong khi **KNN** phải báo nhầm thêm **5 ca** (`FP = 20`) và **CatBoost** phải báo nhầm thêm **8 ca** (`FP = 23`, do xác suất sau 300 vòng bị phân cực làm ngưỡng $F_2$ hạ xuống `0,0092`).

---

### 5.2. Dataset B — Diabetes Readmission ($N_{\text{test}} = 20.031$: 2.319 dương / 17.712 âm)

| Mô hình | AP *(Chính)* | ROC-AUC | Ngưỡng $F_2$ | $F_2$ | Recall | Precision | Specificity | Tỷ lệ gắn cờ | Brier | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** *(d=6, lr=0,1, l2=3)* | **0,2382** | **0,6700** | `0,0757` | **0,4287** | `80,34%` | **14,96%** | **40,20%** | **62,18%** *(12.455)* | **0,0971** | 1.863 | **10.592** | **7.120** | 456 |
| **Logistic Regression** *(L2, C=0,1)* | `0,2202` | `0,6624` | `0,0793` | `0,4225` | `79,82%` | `14,66%` | `39,15%` | `63,04%` *(12.628)* | `0,0981` | 1.851 | 10.777 | 6.935 | 468 |
| **KNN** *(k=31, distance)* | `0,1839` | `0,6107` | `0,0335` | `0,3999` | **86,72%** | `12,68%` | `21,78%` | `79,20%` *(15.865)* | `0,1014` | **2.011** | 13.854 | 3.858 | **308** |

**Nhận xét và sự đảo chiều thứ hạng trên Diabetes:**
* **Xếp hạng mô hình:** Khi chuyển sang bài toán lớn (59.372 lượt `fit`), mất cân bằng mạnh (11,58% dương tính) và có 36 biến phân loại độ phân giải cao (mã ICD-9 `diag_1/2/3`), **thứ hạng đảo chiều hoàn toàn**: **CatBoost** vươn lên dẫn đầu ở mọi chỉ số chính (AP `0,2382` — cao hơn gấp đôi mốc nền `0,1158`, ROC-AUC `0,6700`, $F_2$ `0,4287`, Brier `0,0971`). **Logistic Regression** đứng thứ hai (`AP = 0,2202`), còn **KNN** tụt lại rõ rệt (`AP = 0,1839`) do lời nguyền số chiều khi tính khoảng cách Euclidean trên không gian One-Hot lớn.
* **Bỏ sót (FN) so với báo nhầm (FP):**
  * **CatBoost so với Logistic:** CatBoost vừa **bỏ sót ít hơn 12 ca** (`FN = 456` so với `468`), vừa **giảm được 185 ca báo nhầm** (`FP = 10.592` so với `10.777`) với tỷ lệ gắn cờ thấp nhất (`62,18%`).
  * **KNN so với CatBoost:** KNN có số ca bỏ sót thấp nhất (`FN = 308`, giảm `148` ca FN so với CatBoost), nhưng cái giá phải trả cực lớn: phải **báo nhầm thêm tới `3.262` lượt** (`FP = 13.854`, đẩy tỷ lệ gắn cờ lên `79,20%` toàn bộ lượt xuất viện — gần 4/5 bệnh nhân đều bị cảnh báo).

---

### 5.3. Phân tích các ca lỗi cực trị (FN và FP) của CatBoost

Các ca sai cực trị (xác suất nghiêng mạnh nhất về lớp dự đoán sai) được trích xuất từ `algorithm/CatBoost/artifacts/{heart,readmission}/extreme_errors.csv`:

| Hồ sơ | Loại lỗi | Nhãn thật | Xác suất ($P$) | Ngưỡng $F_2$ | Dự đoán | Giải thích hành vi mô hình từ đặc trưng thật |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cleveland · `sample_id = 92`** | **FP** *(Cleveland có `0` ca FN)* | `0` | `0,9838` | `0,0092` | `1` | Bệnh nhân nam 62 tuổi mang đồng thời **2 chỉ dấu nguy cơ mạnh nhất** của CatBoost: `thal = 7.0` (tầm quan trọng 16,55%) và `ca = 3.0` (14,39%), kèm `oldpeak = 1,8`, `slope = 2,0`, `chol = 231`. Hồ sơ gần như trùng khớp nhóm bệnh tim nặng nên mô hình đẩy xác suất lên `98,38%`. |
| **Diabetes · `encounter_id = 18298074`** | **FN** | `1` | `0,0225` | `0,0757` | `0` | Bệnh nhi nam `[0-10)` tuổi, nằm viện ngắn (`2` ngày), chỉ 1 mã chẩn đoán (`250.01`), xuất viện về nhà bình thường (`discharge_disposition_id = 1`) và **không có tiền sử nội trú/cấp cứu năm trước** (`number_inpatient = 0, number_emergency = 0`). Hai biến quan trọng nhất (`number_inpatient` 23,27% và `discharge_disposition_id` 12,28%) đều ở mức rủi ro rất thấp nên bị bỏ sót. |
| **Diabetes · `encounter_id = 257757342`** | **FP** | `0` | `0,7581` | `0,0757` | `1` | Bệnh nhân nữ `[20-30)` tuổi có lịch sử sử dụng dịch vụ y tế rất dày đặc: **`11` lượt nội trú** và **`5` lượt cấp cứu** năm trước, thay đổi giảm liều insulin (`insulin = Down, change = Ch`) và tự ý bỏ viện (`discharge_disposition_id = 7`, *Left AMA*). Tín hiệu lịch sử đẩy rủi ro lên `75,81%`, nhưng thực tế không ghi nhận quay lại hệ thống trong 30 ngày. |

* **Hạn chế của cách giải thích:** `feature_importance` của CatBoost phản ánh mức đóng góp trung bình toàn cục, chưa tách riêng hiệu ứng cục bộ cho từng ca; dữ liệu hành chính bệnh viện cũng không ghi nhận yếu tố ngoại viện sau xuất viện (tuân thủ thuốc tại nhà hoặc tái nhập viện ở bệnh viện khác ngoài mạng lưới).

---

### 5.4. Phân tích hồ sơ mà ba mô hình bất đồng

Từ các file `benchmark/results/disagreement_cases_{heart,readmission}.csv` (`12` hồ sơ bất đồng trên Cleveland và `7.677` lượt bất đồng trên Diabetes), ta đối chiếu trực tiếp hai hồ sơ tiêu biểu:

#### Ca bất đồng 1 — Cleveland `sample_id = 212` (Nhãn thật: `0` – Không bệnh tim)
* **Hồ sơ bệnh nhân:** Nam 41 tuổi, `cp = 3`, huyết áp `130`, `chol = 214`, `thalach = 168`, `exang = 0`, `oldpeak = 2,0`, `slope = 2`, `restecg = 2`, **`ca = 0`**, **`thal = 3`** (bình thường).

| Mô hình | Xác suất lớp 1 ($P$) | Ngưỡng $F_2$ | Dự đoán | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| **KNN (Tùng)** | `0,1568` | `0,1533` | `1` | **Báo nhầm (FP)** |
| **Logistic Regression (Hoàng)** | `0,2002` | `0,1632` | `1` | **Báo nhầm (FP)** |
| **CatBoost (Khải)** | `0,0069` | `0,0092` | `0` | **Đúng (TN)** |

* **Giải thích sự bất đồng:** Các chỉ số điện tâm đồ bất lợi (`oldpeak = 2,0`, `slope = 2`, `restecg = 2`) kéo xác suất của **Logistic** (tổ hợp tuyến tính cộng dồn trọng số) và **KNN** (gần các láng giềng có `oldpeak` cao) vượt nhẹ ngưỡng $F_2$ dẫn tới báo nhầm. Ngược lại, **CatBoost** học tương tác phi tuyến qua cây quyết định, ưu tiên tổ hợp hai biến chẩn đoán cốt lõi đều bình thường (`thal = 3` và `ca = 0`) cùng tuổi trẻ (41 tuổi) và nhịp tim gắng sức tốt (`thalach = 168`) nên phân loại chính xác là âm tính.

#### Ca bất đồng 2 — Diabetes `encounter_id = 183776580` (Nhãn thật: `1` – Tái nhập viện `<30` ngày)
* **Hồ sơ lượt nằm viện:** Nam `[50-60)` tuổi, nằm viện 5 ngày, 63 xét nghiệm, 20 thuốc, **`number_inpatient = 1`**, **`A1Cresult = >8`** (đường huyết kiểm soát kém), tổ hợp chẩn đoán tim mạch và suy tim (`diag_1 = 414`, `diag_2 = 411`, `diag_3 = 428`), xuất viện về nhà (`discharge_disposition_id = 1`).

| Mô hình | Xác suất lớp 1 ($P$) | Ngưỡng $F_2$ | Dự đoán | Kết luận |
| :--- | :---: | :---: | :---: | :--- |
| **KNN (Tùng)** | `0,0326` | `0,0335` | `0` | **Bỏ sót (FN)** |
| **Logistic Regression (Hoàng)** | `0,0777` | `0,0793` | `0` | **Bỏ sót (FN)** |
| **CatBoost (Khải)** | `0,0997` | `0,0757` | `1` | **Đúng (TP)** |

* **Giải thích sự bất đồng:** Vì bệnh nhân xuất viện về nhà (`discharge_disposition_id = 1`) và chỉ có 1 lần nội trú trước đó, cả **KNN** (`0,0326 < 0,0335`) và **Logistic** (`0,0777 < 0,0793`) đều cho xác suất ngay sát dưới ngưỡng $F_2$ nên bỏ sót ca tái nhập viện này. Trong khi đó, **CatBoost** tận dụng khả năng chia nhánh kết hợp nhiều đặc trưng phân loại để nắm bắt tương tác nguy cơ cao giữa tiền sử nội trú (`number_inpatient = 1`), đường huyết cao (`A1C > 8`) và tổ hợp mã bệnh tim mạch/suy tim (`414/411/428`), đẩy xác suất lên `0,0997` và bắt đúng ca bệnh.
