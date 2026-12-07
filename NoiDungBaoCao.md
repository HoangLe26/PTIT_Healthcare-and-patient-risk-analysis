| Phần | Tên phần đề xuất | Nội dung cần báo cáo |
|---|---|---|
| **1** | **Giới thiệu, mục tiêu và đóng góp của đề tài** | Nêu hai câu hỏi: *Hồ sơ hiện tại có dấu hiệu bệnh tim theo nhãn dữ liệu không? Tại thời điểm xuất viện, bệnh nhân có khả năng tái nhập viện trong dưới 30 ngày không?* Giải thích giá trị chung của đề tài: so sánh khả năng dự đoán, đo số ca bỏ sót và báo nhầm, đồng thời xác định khi nào kết quả còn mơ hồ. |
| **2** | **Dữ liệu và phân tích khám phá** | Với mỗi dataset, trình bày nguồn UCI, một dòng đại diện cho gì, đầu vào, nhãn, số mẫu và tỷ lệ lớp dương. Đi sâu vào hai điểm ảnh hưởng đến mô hình: Cleveland có ít hồ sơ; Diabetes có lớp dương ít và một bệnh nhân có thể xuất hiện nhiều lần. |
| **3** | **Phương pháp học máy** | Giới thiệu **KNN, Logistic Regression và CatBoost**. Với mỗi thuật toán, trả lời ba câu: *Mô hình tạo dự đoán bằng cách nào? Dữ liệu cần được xử lý ra sao? Nhóm đã thử và chọn tham số nào?* Cấu trúc này giúp phần lý thuyết gắn trực tiếp với code và thí nghiệm. |
| **4** | **Thiết kế thực nghiệm và tiêu chí đánh giá** | Trình bày cách chia `fit`, `threshold`, `calibration`, `test`; cách dùng cross-validation và tách theo bệnh nhân ở Diabetes. Giải thích **ROC-AUC** đo khả năng xếp hạng trên Cleveland, **Average Precision** phù hợp với lớp tái nhập viện ít gặp, còn **F2** được dùng để chọn ngưỡng khi nhóm ưu tiên hạn chế bỏ sót. |
| **5** | **Kết quả, so sánh và phân tích lỗi** | Lập **hai bảng**, mỗi dataset một bảng gồm ba thuật toán. Sau mỗi bảng, giải thích mô hình nào xếp hạng tốt hơn, mô hình nào bỏ sót ít hơn và phải báo nhầm thêm bao nhiêu. Chọn ít nhất một hồ sơ mà các mô hình bất đồng, đối chiếu xác suất, ngưỡng và nhãn thật để giải thích. |
| **6** | **Kiến thức mở rộng: Conformal Prediction** | Đặt câu hỏi: *Khi yêu cầu độ bao phủ 90% hoặc 95%, bao nhiêu hồ sơ còn nhận được một nhãn duy nhất?* Giải thích ngắn cách tạo tập nhãn, rồi trình bày kết quả của ba mô hình. Đọc **độ bao phủ thực tế** cùng **tỷ lệ một nhãn, hai nhãn và tập rỗng**. |
| **7** | **Thảo luận, hạn chế và kết luận** | Quay lại hai câu hỏi ban đầu và trả lời bằng số liệu. Nêu phạm vi kết luận: tập test Cleveland nhỏ, Diabetes là dữ liệu lịch sử và các tập test đã được xem ở đợt trước. Đề xuất kiểm chứng trên dữ liệu từ nguồn mới trước khi suy rộng sang môi trường bệnh viện. |

Về phần code:
| Phần báo cáo | Nên đưa code nào? |
|---|---|
| **1. Giới thiệu và contribution** | Dùng lời để nêu bài toán, giá trị và đóng góp. Phần này không cần code. |
| **2. Dataset và tiền xử lý** | Đưa một ví dụ về cách lấy `X`, `y` hoặc chuẩn hóa và mã hóa đặc trưng. Với Diabetes, minh họa cách kiểm tra một bệnh nhân chỉ thuộc một tập. |
| **3. Ba thuật toán** | **Mỗi thuật toán một đoạn code cốt lõi**: KNN lấy láng giềng và bỏ phiếu; Logistic huấn luyện rồi lấy xác suất lớp 1; CatBoost khai báo cấu hình và huấn luyện. Đặt đoạn code ngay sau phần giải thích thuật toán tương ứng. |
| **4. Thiết kế thực nghiệm và tiêu chí** | Đưa đoạn chọn ngưỡng tối đa hóa F2 trên tập `threshold`. Đây là quyết định ảnh hưởng trực tiếp đến số ca bỏ sót và báo nhầm. |
| **5. Kết quả và phân tích lỗi** | Ưu tiên **bảng số liệu và hồ sơ thật**. Ví dụ, với hồ sơ Cleveland 271, ghi xác suất Logistic `0,741`, ngưỡng `0,1632`, dự đoán `1`, nhãn thật `0`, rồi giải thích vì sao mô hình báo nhầm. |
| **6. Conformal Prediction** | Nên có một đoạn code minh họa **từ xác suất đến tập nhãn**. Cho người đọc thấy cùng một hồ sơ có thể nhận `{0}`, `{1}`, `{0, 1}` hoặc tập rỗng, rồi liên hệ với bảng bao phủ 90% và 95%. |
| **7. Thảo luận và kết luận** | Dùng kết quả để trả lời câu hỏi nghiên cứu. Dẫn tới phụ lục hoặc repo nếu người đọc muốn chạy lại. |