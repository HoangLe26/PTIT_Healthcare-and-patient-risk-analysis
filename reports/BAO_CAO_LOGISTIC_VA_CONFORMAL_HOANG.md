# Logistic Regression và độ bất định của ba mô hình

## Chọn cấu hình Logistic Regression

Với mỗi dataset, nhóm thử sáu cấu hình kết hợp C ∈ {0,01; 0,1; 1} và điều chuẩn L1/L2. C nhỏ tăng mức phạt hệ số. Mỗi lượt CV chỉ học trung vị điền thiếu, phép chuẩn hóa biến số và mã hóa one-hot từ phần huấn luyện của fold đó. Cleveland dùng 5 fold phân tầng. Diabetes dùng 3 fold tách theo bệnh nhân.

Cả hai bộ đều chọn **L2, C = 0,1** vì cấu hình này đạt điểm CV trung bình cao nhất theo chỉ số chính đã chốt: ROC-AUC 0,9214 trên Cleveland và Average Precision 0,2140 trên Diabetes. Sau khi fit lại trên tập fit, nhóm chọn ngưỡng tối đa hóa F2 trên tập threshold riêng. Nguồn: [code](../algorithm/Logistic/run_logistic.py), [CV Cleveland](../algorithm/Logistic/artifacts/heart/cv_results.csv), [CV Diabetes](../algorithm/Logistic/artifacts/readmission/cv_results.csv).

| Tập test | Chỉ số chính | Ngưỡng | TP / FP / TN / FN | Recall | Precision | F2 |
|---|---:|---:|---|---:|---:|---:|
| Cleveland, 61 hồ sơ | ROC-AUC 0,9578 | 0,1632 | 28 / 15 / 18 / 0 | 100% | 65,1% | 0,9032 |
| Diabetes, 20.031 lượt | AP 0,2202 | 0,0793 | 1.851 / 10.777 / 6.935 / 468 | 79,8% | 14,7% | 0,4225 |

Trên Cleveland, mô hình phát hiện đủ 28 ca dương trong mẫu test nhỏ. Trên Diabetes, tỷ lệ dương là 11,6%. Mô hình xếp hạng tốt hơn mốc AP theo tỷ lệ dương, nhưng tại ngưỡng ưu tiên recall, chỉ khoảng 15 trong 100 lượt bị gắn cờ có ghi nhận tái nhập viện sớm.

## Hệ số và các ca sai

Logistic cộng hệ số chặn và các đóng góp βⱼxⱼ để tính log-odds rồi đổi thành xác suất. Với biến số, xⱼ là giá trị đã chuẩn hóa. Với biến one-hot, so sánh hai hạng mục bằng hiệu hai hệ số. Chẳng hạn, ở Cleveland, đổi mã thal từ 3 sang 7 khi giữ các biến khác cố định làm log-odds tăng 0,463 − (−0,482) = 0,945. Các hệ số mô tả quan hệ mô hình học được từ dữ liệu quan sát.

Nhóm chọn FP có xác suất lớp dương cao nhất và FN có xác suất thấp nhất trong từng tập. Các đóng góp dưới đây được tính từ pipeline cuối và đã đối chiếu xác suất với [dự đoán Cleveland](../algorithm/Logistic/artifacts/heart/test_predictions.csv) và [dự đoán Diabetes](../algorithm/Logistic/artifacts/readmission/test_predictions.csv).

| Hồ sơ | Diễn giải |
|---|---|
| Cleveland 271 · FP | Xác suất 0,741 vượt ngưỡng 0,163. Mã cp=4 (+0,461), oldpeak (+0,425) và huyết áp lúc nghỉ (+0,337) đẩy điểm lên, dù ca=0 kéo điểm xuống (−0,555). Nhãn thật là 0. Cleveland có 0 FN ở ngưỡng này. |
| Diabetes 277605918 · FP | Xác suất 0,940 vượt xa ngưỡng 0,079. Số lần điều trị nội trú trước đó đóng góp +3,345 và số lần cấp cứu +0,948. Lịch sử sử dụng dịch vụ đẩy điểm lên mạnh, nhưng lượt này có nhãn âm. |
| Diabetes 176178870 · FN | Xác suất 0,029 dưới ngưỡng 0,079. Mã xuất viện 1 (−0,529), mã chẩn đoán phụ 272 (−0,363) và mã chẩn đoán chính 786 (−0,272) đều kéo điểm xuống. Lượt này thực tế có ghi nhận tái nhập viện sớm. |

Đây là các ca sai cực trị, nên cần đọc cùng tổng số FP/FN để đánh giá mức phổ biến của lỗi. Những tập test này đã được xem trong đợt thực nghiệm trước.

## Conformal Prediction trên ba mô hình cuối

[Bảng 12 dòng đầy đủ](conformal_final_12rows.csv) ghép từ kết quả chính thức của [KNN](../algorithm/KNN/artifacts/conformal_4rows_for_hoang.csv), [Logistic](../algorithm/Logistic/artifacts/conformal_4rows_for_hoang.csv) và [CatBoost](../algorithm/CatBoost/artifacts/conformal_4rows_for_hoang.csv). Logistic dùng L2, C = 0,1 trên cả hai bộ. Mỗi mức mục tiêu dùng phân vị hiệu chỉnh của điểm 1 − p(nhãn thật). Độ bao phủ thực tế là tỷ lệ tập dự đoán chứa nhãn thật. Một tập có đúng một nhãn có thể vẫn sai.

| Dataset · mục tiêu | KNN: bao phủ / số ca một nhãn | Logistic: bao phủ / số ca một nhãn | CatBoost: bao phủ / số ca một nhãn |
|---|---:|---:|---:|
| Cleveland · 90% | 100% / 15 | 100% / 27 | 96,72% / 27 |
| Cleveland · 95% | 100% / 5 | 100% / 6 | 100% / 1 |
| Diabetes · 90% | 90,51% / 13.858 | 90,51% / 13.839 | 90,65% / 13.853 |
| Diabetes · 95% | 95,10% / 9.021 | 95,16% / 9.924 | 95,02% / 10.091 |

**Cleveland.** Với 36 hồ sơ hiệu chỉnh và 61 hồ sơ test, CatBoost gần mục tiêu 90% nhất. Ở mức 95%, cả ba đều bao phủ toàn bộ test, nhưng chỉ đưa ra đúng một nhãn cho 1–6 hồ sơ. Các hồ sơ còn lại đều nhận cả hai nhãn.

**Diabetes.** Đánh giá Conformal lấy lượt có encounter_id nhỏ nhất mỗi bệnh nhân, được 7.024 người hiệu chỉnh và 13.951 người test. Ở mức 90%, KNN và Logistic gần mục tiêu nhất; có lần lượt 93, 112 và 98 tập rỗng với KNN, Logistic và CatBoost. Ở mức 95%, CatBoost gần mục tiêu nhất và cho nhiều kết quả một nhãn nhất (10.091/13.951, khoảng 72,33%). Các tỷ lệ bao phủ là kết quả chung trên tập test; riêng lớp tái nhập viện có thể có độ bao phủ khác.
