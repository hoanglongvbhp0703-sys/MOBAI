# MIRAGE Mobile

Ứng dụng nghiên cứu Android Native dùng Kotlin, Jetpack Compose và inference ngoại tuyến. Phạm vi theo [SRS v2.0](MIRAGE_Mobile_SRS_v2.0.docx). Survey AiOIR mô tả giao thức năm dạng suy thoái và thảo luận tác vụ thị giác downstream. Ứng dụng báo cáo chất lượng phục hồi và thay đổi của YOLO trên các cặp ảnh, sau khi người dùng chạy từng luồng. [Survey AiOIR](https://arxiv.org/abs/2410.15067) · [MIRAGE](https://arxiv.org/html/2505.18679v2)

## Build và sử dụng

- Mở thư mục chứa `settings.gradle.kts` trong Android Studio. Gradle daemon dùng JDK 21 theo `gradle/gradle-daemon-jvm.properties`. Cài Android SDK Platform 35. APK hỗ trợ máy arm64-v8a dùng Android 10 trở lên.
- Build bằng `./gradlew :app:assembleDebug`. Android Studio có thể build từ menu **Build APK(s)**. APK nằm tại `app/build/outputs/apk/debug/app-debug.apk`.
- Trong **Trang chủ**, chọn **Phục hồi ảnh** để chạy MIRAGE hoặc **Chạy YOLO** để phát hiện hay phân đoạn. Chọn ảnh mẫu trong **Bộ dữ liệu** hoặc nhập ảnh từ máy.
- Trong **Chạy YOLO**, chọn **Ảnh không phục hồi** để xử lý trực tiếp ảnh gốc hoặc **Ảnh phục hồi** để chạy MIRAGE trước. Sau đó chọn **Bounding box** (YOLO11n) hoặc **Instance mask** (YOLO11n-seg). **Lịch sử** cho phép xem lại, lọc, xóa và xuất kết quả.
- Trong **Đánh giá YOLO**, bấm **Chọn tất cả 25 ảnh** để lấy toàn bộ tập có nhãn hoặc chọn ảnh riêng. Chọn YOLO11n (bounding box) hoặc YOLO11n-seg (instance mask) và chế độ thực thi. Bảng và biểu đồ so sánh mAP@50 và mAP@50:95 trên ảnh gốc và ảnh đã phục hồi. Bảng báo chênh lệch theo điểm phần trăm và backend thực tế của từng model.
- Với MIRAGE, mỗi lượt benchmark đo một mảnh 256×256 ở góc trên trái, không bao gồm đọc ảnh, chia và ghép mảnh. Benchmark thực hiện 5 warm-up và 50 lần đo cho mỗi model, ảnh và chế độ thực thi. Thời gian bao gồm suy luận, đồng bộ và đưa output ra bộ nhớ ứng dụng. Kết quả hiển thị trạng thái `Not run` trước khi chạy. Benchmark, parity Android và kiểm chứng evaluator trên điện thoại thuộc giai đoạn xác minh sau.

### Khi Android Studio đợi thiết bị

`Gradle sync finished` xác nhận Gradle đã đồng bộ. Nếu Run báo `device offline`, mở emulator trong **Device Manager**, đợi Android vào màn hình chính và dùng **Run** lại. Nếu vẫn offline, dừng emulator rồi chọn **Cold Boot Now**. Cách này giữ dữ liệu máy ảo. Có thể dùng `adb devices -l` để xem trạng thái `device` trước khi Run và `adb shell getprop sys.boot_completed` để kiểm tra Android đã khởi động xong (giá trị `1`).

Ảnh BSD68 kích thước nhỏ phù hợp để kiểm tra nhanh trên emulator. App hiển thị các bước nạp model, phục hồi, tính chỉ số và lưu kết quả. Dùng điện thoại thật để thu benchmark.

## Dữ liệu

Có 25 cặp từ test split, mỗi nhóm 5 ảnh. Tiêu chí chọn là ảnh có ít nhất một đối tượng dễ nhận biết thuộc danh mục COCO trên ảnh tham chiếu. Danh sách và nguồn của từng ảnh ở `tools/test_selection.json`. [Hướng dẫn test split AdaIR](https://github.com/c-yn/AdaIR/blob/main/INSTALL.md)

| Nhóm | Dataset | Split | Cặp ảnh | Ảnh có nhãn COCO |
| --- | --- | --- | ---: | ---: |
| Noise | BSD68 | test, Gaussian σ=25, seed cố định từng ảnh | 5 | 5 |
| Rain | Rain100L | test | 5 | 5 |
| Haze | RESIDE SOTS | test/outdoor | 5 | 5 |
| Blur | GoPro | test | 5 | 5 |
| LowLight | LOL-v1 | test/eval15 | 5 | 5 |

Cả 25 cặp ảnh mẫu có nhãn COCO để đánh giá bounding box và instance mask. Bộ nhãn gồm 6 ảnh pilot và 19 ảnh từ bản nháp đã rà soát trong `tools/annotations`. Nhãn bám theo ảnh sạch. Một số vật thể ở xa, bị che khuất hoặc khó nhận diện có thể chưa được gắn nhãn. **Đánh giá YOLO** dùng cùng tập con có nhãn hợp lệ cho hai nhánh và trả `N/A` khi tập con thiếu nhãn dương cho tác vụ đã chọn.

SSIM dùng RGB 8-bit, cửa sổ đều 11×11, biên valid, K1=0,01 và K2=0,03. AP dùng nội suy 101 điểm recall, IoU 0,50–0,95, matching theo lớp, xử lý ignore/crowd và giới hạn 100 dự đoán mỗi lớp/ảnh ở evaluator. Mask polygon được raster hóa theo tâm pixel. Đối chiếu sai số với pycocotools thuộc bước xác minh tiếp theo. [COCO API](https://github.com/cocodataset/cocoapi)

Để tái tạo bộ dữ liệu, tải đúng các đường dẫn nguồn trong selection, giải nén về thư mục gốc có cùng cấu trúc, rồi chạy:

```sh
python tools/prepare_dataset.py tools/test_selection.json --source-root /path/to/test-data
```

## Model và backend

| Model | CPU | GPU hoặc Hybrid / Auto |
| --- | --- | --- |
| MIRAGE Small 5-degradation | ONNX FP32, NCHW, padding phản chiếu bội số 8 rồi crop | Cùng model ONNX qua WebGPU (Vulkan trên Android). |
| YOLO11n Detection | ONNX FP32 640×640 | LiteRT FP32 640×640 |
| YOLO11n Segmentation | ONNX FP32 640×640 | LiteRT FP32 640×640 |
| YOLO11n Classification | ONNX FP32 224×224, ImageNet-1K | CPU-only |

APK dùng checkpoint MIRAGE chính thức do người dùng cung cấp. Model ONNX giữ các trọng số inference và giữ dynamic depthwise convolution, dùng số nhóm kênh cố định theo hợp đồng batch 1 để giảm số toán tử khi xuất ONNX. Script dùng tải trọng số nghiêm ngặt và đối chiếu với output của mạng gốc trước khi export. SHA-256 của checkpoint và mỗi model mobile nằm cạnh model trong manifest. [Checkpoint chính thức](https://drive.google.com/file/d/13C-eso1XB5VlTUCmubzrEAB4b_aSsHzb/view) · [Mã MIRAGE](https://github.com/Amazingren/MIRAGE/tree/926dc83646272a0d99b36f4bff496985ab064795)

Trong **Phục hồi ảnh**, MIRAGE dùng cùng graph ONNX cho ba chế độ. **GPU-only** tắt CPU fallback ở ONNX Runtime và chỉ báo thành công nếu profile xác nhận các toán tử chạy trên WebGPU. **Hybrid / Auto** giữ tích chập đầu ra trên CPU và chỉ ghi nhận Hybrid khi profile có cả toán tử CPU và WebGPU. JSON của từng lượt phục hồi hoặc benchmark ghi số toán tử theo backend. Thiết bị cần hỗ trợ WebGPU qua Vulkan. Nếu Hybrid không khả dụng, tùy chọn **Dùng CPU khi Auto gặp lỗi** cho phép chạy lại bằng CPU. [ONNX Runtime WebGPU](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)

Trong **Đánh giá YOLO**, cả hai model dùng cùng graph ONNX ở chế độ CPU, GPU-only và Hybrid. CPU dùng ONNX Runtime trên CPU. GPU-only và Hybrid dùng WebGPU có profile, với phép tích chập đầu tiên của YOLO chạy trên CPU ở chế độ Hybrid. Cùng một phiên YOLO xử lý ảnh gốc và ảnh đã phục hồi. MIRAGE xử lý ảnh gốc bằng mảnh 256×256, ghép đúng kích thước ban đầu trước khi chạy YOLO. Nhãn COCO và dự đoán dùng cùng hệ tọa độ ảnh gốc. Các màn hình **Chạy YOLO** và **Benchmark** vẫn dùng LiteRT GPU delegate cho YOLO ở chế độ **Hybrid / Auto**, với trạng thái `Unverified`. GPU-only của YOLO trong hai màn hình này trả `Unsupported`. [LiteRT GPU](https://developers.google.com/edge/litert/performance/gpu)

### Tái tạo model

Dùng Python 3.12 trong môi trường riêng. Ba checkpoint YOLO v8.3.0 nằm trong `models/original`. Checkout mã MIRAGE ở commit được ghi trong lệnh. Model được đóng gói trong APK từ `app/src/main/assets/models`; các tệp nhị phân này bị loại khỏi Git mặc định. [YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [YOLO11n-seg](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt)

```sh
python -m pip install -r tools/requirements.txt
git clone https://github.com/Amazingren/MIRAGE.git /path/to/MIRAGE
git -C /path/to/MIRAGE checkout 926dc83646272a0d99b36f4bff496985ab064795
python tools/export_models.py \
  --mirage ./5Deg_small.ckpt --mirage-repo /path/to/MIRAGE \
  --yolo models/original/yolo11n.pt --yolo models/original/yolo11n-seg.pt \
  --yolo models/original/yolo11n-cls.pt
```

Để xuất LiteRT cho hai model phát hiện và phân đoạn, dùng `--yolo-tflite` với cùng lệnh YOLO sau khi cài `tools/requirements-litert.txt`. Converter có thể tải dữ liệu hiệu chuẩn trong thư mục tạm, dù APK dùng model FP32.

APK debug dùng cho nghiên cứu cục bộ. Khi phân phối, áp dụng điều khoản của từng dataset/weights. GoPro được phát hành theo CC BY 4.0 và được ghi nguồn trong manifest. Xem điều khoản YOLO AGPL-3.0/Enterprise và điều khoản của nguồn dữ liệu tương ứng. [GoPro](https://seungjunnah.github.io/Datasets/gopro.html) · [Ultralytics licensing](https://www.ultralytics.com/license)

## Xử lý ảnh và kiểm tra trên Android

MIRAGE dùng ONNX FP32. Các mảnh 256×256 chồng lấn tối thiểu 32 px trên mỗi trục cần chia. App giữ phần giữa của vùng chồng lấn bằng cách chia đôi vùng này cho hai mảnh kề nhau. Chiều nhỏ hơn 256 được đệm phản chiếu. Ảnh xuất giữ nguyên số pixel theo từng chiều. Thời gian suy luận phục hồi là tổng thời gian của các mảnh.

Trên máy Android ARM64 thử nghiệm, chạy các lệnh dưới đây từ thư mục dự án với một thiết bị kết nối. Chạy benchmark khi thiết bị rảnh. Các kết quả đo được lưu trong Lịch sử của app. Chỉ cài APK kiểm thử khi cần tự động hóa.

```sh
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell am instrument -w -e job tiles vn.mirage.mobile.test/vn.mirage.mobile.CourseworkRunner
adb shell am instrument -w -e job benchmark vn.mirage.mobile.test/vn.mirage.mobile.CourseworkRunner
adb shell am instrument -w -e job Detection -e mode CPU vn.mirage.mobile.test/vn.mirage.mobile.CourseworkRunner
adb shell am instrument -w -e job Segmentation -e mode CPU vn.mirage.mobile.test/vn.mirage.mobile.CourseworkRunner
```

Có thể thay CPU bằng GPU khi thiết bị hỗ trợ WebGPU. Kiểm tra trạng thái Complete và 5/5 + 50/50 của từng chế độ trước khi dùng kết quả đo. Không dùng số liệu trên máy ảo để suy ra tốc độ của điện thoại thật.
