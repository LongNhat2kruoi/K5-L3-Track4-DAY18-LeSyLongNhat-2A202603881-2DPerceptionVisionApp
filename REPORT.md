# Recycle Sorter — phân loại rác tái chế

## 1. Ý tưởng

Recycle Sorter nhận ảnh một vật thể và dự đoán vật đó thuộc giấy, nhựa hay lon/kim loại. Người dùng mục tiêu là người phân loại rác tại nhà hoặc trong lớp học. Mục tiêu ban đầu là accuracy test ít nhất 0,80 trên ảnh cùng miền dữ liệu; đây chưa phải cam kết cho rác ngoài đời.

## 2. Dữ liệu (data card)

Nguồn chính là TrashNet của Gary Thung và Mindy Yang, tải từ Hugging Face; ba lớp `paper`, `plastic`, `metal` có lần lượt 594, 482 và 410 ảnh. Bản nén resize ở `data/raw/trashnet/dataset-resized.zip`, ảnh đã chọn trong `data/raw/trashnet/dataset-resized/`; nguồn và giấy phép MIT được ghi trong `data/raw/trashnet/README.md` và `LICENSE`. Tôi bổ sung hai ảnh tự chụp trong `data/own/`: một chai nước nhựa và một cốc mang đi, gán nhãn theo vật liệu chính của thân cốc là giấy. Nhãn ảnh TrashNet kế thừa từ thư mục nguồn; hai ảnh cá nhân được rà thủ công. Split seed 18 có train 1.041 ảnh, val 222 và test 225; hai ảnh cá nhân cùng buổi chụp được giữ nguyên nhóm trong train, không đưa vào val/test. TrashNet không có mã phiên chụp nên phần ảnh tải về vẫn phải chia phân tầng ngẫu nhiên, chưa loại trừ được ảnh gần giống giữa các tập. Hai ảnh tự chụp là phần bổ sung nhỏ, chưa đại diện các bối cảnh thực tế.

## 3. Model và train

Fine-tune MobileNetV3-Small pretrained ImageNet; thay lớp cuối thành ba lớp và mở khóa block đặc trưng cuối. Train 8 epoch, ảnh 160×160, batch 32, AdamW learning rate 0,001, weight decay 0,0005, seed 18; augmentation gồm lật ngang, xoay ±12 độ và jitter màu nhẹ. Hai ảnh tự chụp chỉ được thêm vào train. Log từng epoch ở `docs/train-log.csv`, cấu hình ở `models/config.json`, checkpoint tốt nhất theo accuracy val ở `models/recycle_mobilenet_v3_small.pt`. Accuracy val tốt nhất là 0,914 tại epoch 6.

## 4. Đo trung thực

Kết quả test: Accuracy = 0.8978. Macro-F1 = 0.8889 trên 225 ảnh test TrashNet, với argmax mặc định; hai ảnh tự chụp không nằm trong test. Bảng confusion matrix và precision/recall từng lớp ở `docs/test-metrics.txt`. Có 23 lỗi: kim loại bị đoán là nhựa 10 lần và giấy 1 lần; nhựa bị đoán là kim loại 7 lần hoặc giấy 4 lần; giấy bị đoán là nhựa 1 lần. Trong ảnh lỗi, lon có nhãn màu bị nhầm thành nhựa, hộp kim loại phản sáng bị đoán là nhựa, còn một lon đồ ăn bị đoán là giấy. Ảnh lỗi và ảnh tổng hợp ở `docs/test-errors/`. Phép đo vẫn có giới hạn vì tập test chỉ gồm TrashNet, split ngẫu nhiên và nhãn test kế thừa từ nguồn.

![Ví dụ 12 lỗi dự đoán trên tập test](docs/test-errors/contact-sheet.jpg)

## 5. App

App Streamlit cho phép tải ảnh JPG/PNG, hiển thị ảnh đầu vào, nhãn dự đoán tiếng Việt, độ tin cậy và điểm của cả ba lớp. Demo là `docs/demo.png`; app chạy tương tác bằng `streamlit run src/app.py`. Đây là công cụ gợi ý phân loại một vật thể mỗi lần, không phát hiện nhiều vật trong một khung hình.

## 6. Thử nghiệm thêm (tuỳ chọn)

Chọn checkpoint theo accuracy validation qua tám epoch; checkpoint ở epoch 8 đạt val accuracy 0,914. Chưa làm ablation hoặc baseline zero-shot; test chỉ được chạy sau khi chốt checkpoint theo val.

## 7. Hạn chế và bước tiếp

TrashNet có nền chụp sạch và ít bối cảnh thực tế, còn hai ảnh tự chụp quá ít để đại diện cho điều kiện sử dụng. Mô hình có thể nhầm vật bẩn, bị che, biến dạng hoặc chụp trong ánh sáng khác. TrashNet thiếu nhóm theo phiên chụp nên split ngẫu nhiên có nguy cơ tương quan giữa ảnh. Bước tiếp theo là thu thêm nhiều ảnh mỗi lớp ở nhiều phiên/địa điểm, rà nhãn và đánh giá trên một phiên riêng chưa dùng train/val.

## 8. Cách chạy lại

Từ gốc repo, cài dependencies, tạo split nếu chưa có, train, đo test và khởi động app bằng các lệnh sau. Python 3.10 trở lên được khuyến nghị; checkpoint pretrained ImageNet được torchvision tải tự động lần đầu.

```powershell
python -m pip install -r requirements.txt
python -c "import sys; sys.path.insert(0, 'src'); from data import create_split; create_split()"
python src/train.py
python src/evaluate.py
python src/make_demo.py
streamlit run src/app.py
```

Ảnh dữ liệu nằm trong `data/raw/trashnet/dataset-resized/`; split cố định tại `data/splits.csv`. Model, cấu hình và log nằm trong `models/` và `docs/`. `python verify.py` kiểm tra định dạng báo cáo và demo.
