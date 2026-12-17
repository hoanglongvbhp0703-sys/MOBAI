# MIRAGE Mobile · Nhóm 24

- [Tải APK Android 10 trở lên, ARM64](https://github.com/hoanglongvbhp0703-sys/MOBAI/releases/download/btl-24-v0.1.0/MIRAGE-Mobile.apk)
- [Tải mã nguồn đầy đủ kèm mô hình và dữ liệu](https://github.com/hoanglongvbhp0703-sys/MOBAI/releases/download/btl-24-v0.1.0/MIRAGE_Mobile_Source.zip)
- [Hướng dẫn sử dụng](Huong_dan_su_dung.txt)
- [Benchmark MIRAGE](Ket_qua_Benchmark.pdf) và [đánh giá YOLO](Ket_qua_mAP.pdf)
- [25 ảnh thử](Test_Images) và [13 tệp số liệu gốc](So_lieu)

Để build ngoại tuyến với các mô hình có sẵn, hãy tải MIRAGE_Mobile_Source.zip. Bản ZIP tự sinh của GitHub thiếu các mô hình và dữ liệu trong assets. Lần build đầu cần tải các phụ thuộc Gradle nếu máy chưa có bộ nhớ đệm.

Benchmark dùng một mảnh 256×256, 5 lượt làm nóng và 50 lượt đo mỗi chế độ trên máy ảo API 37 một lõi. Mac chạy đồng thời máy ảo đánh giá YOLO. Kết quả có thể thay đổi trên điện thoại thật.

## SHA-256

```text
4e3f61c02d9702e27f8f5be26a701c4814644ea3eb2ec1680a0591d6ddc36d5c  MIRAGE-Mobile.apk
970148d2256208864beb45a0b67591a97bae56b83838bcfb27f52515ae8210ba  MIRAGE_Mobile_Source.zip
```
