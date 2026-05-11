# Smart Waste Classification - MobileNetV2

Dự án phân loại loại rác chiếm ưu thế trong thùng xe rác, sử dụng MobileNetV2 pretrained ImageNet. Bài toán image classification 1 nhãn/ảnh với 5 class: `plastic`, `metal`, `paper`, `bag_other`, `mixed`.

---

## Dữ liệu

- Tổng ~2.200 ảnh, 5 class, thu thập qua icrawler (Google Images) và dataset TACO/Roboflow
- Cấu trúc thư mục: `data/plastic/`, `data/metal/`, `data/paper/`, `data/bag_other/`, `data/mixed/`
- Nhãn cố định, không chỉnh sửa trong quá trình thực nghiệm
- Split: 80/10/10 (Demo 1–5), 70/15/15 stratified (Demo 4)

---

## Kiến trúc model

```
MobileNetV2 (pretrained ImageNet, frozen)
→ GlobalAveragePooling2D
→ Dense(128, relu)
→ Dropout(0.3)
→ Dense(5)          # logits từ Demo 5 trở đi
```

**Training pipeline:**
- Phase 1: Freeze backbone, train head — Adam `lr=0.001`, 10 epoch
- Phase 2: Unfreeze N layer cuối, fine-tune — Adam `lr=1e-5`, 10 epoch
- Checkpoint theo `val_loss`, `ReduceLROnPlateau`, `EarlyStopping`

---

## Kết quả tổng hợp

| Demo | Test Accuracy | Macro F1 | Điểm nổi bật |
|---|---|---|---|
| Demo 1 | 89.43% | 0.8876 | Baseline |
| Demo 2 | 86.34% | 0.8553 | Overfit val |
| Demo 3 | 85.94% | 0.8510 | Label smoothing, TTA |
| Demo 4 | 88.53% / TTA **90.00%** | 0.8780 | Best top-1 |
| Demo 5 | 87.22% | 0.8640 | Top-2 decision policy |
| Demo 5.1 | 86.78% | 0.8603 | Single-label **98.19%**, honest rejection |
| Demo 5.2 | 86.78% | 0.8582 | Tối ưu tốc độ train |

---

## Ba model đề xuất

### Demo 1 — Best baseline
Model đơn giản nhất, top-1 accuracy cao nhất (89.43%), phù hợp với pipeline fully-automated.

### Demo 4 (TTA) — Best top-1 accuracy
Đạt 90.00% với Test-Time Augmentation. Phù hợp khi cần độ chính xác cao nhất cho single-label prediction.

### Demo 5.1 — Best human-assisted
Thiết kế cho workflow người vận hành xác nhận kết quả:

| Metric | Giá trị |
|---|---|
| Top-1 accuracy | 86.78% |
| Single-label accuracy | **98.19%** |
| Top-2 rank accuracy | 97.36% |
| Ambiguous rate | 26.87% |
| Rescue rate @0.30 | 40.00% |
| ECE (sau scaling) | 0.0439 |
| Mean confidence — đúng | 0.9458 |
| Mean confidence — sai | 0.6878 |

**Decision policy:**
- `single`: `top1_prob ≥ 0.90` và `margin ≥ 0.05` → trả 1 nhãn
- `top2_useful`: ambiguous và `top2_prob ≥ 0.40` → trả 2 nhãn kèm xác suất
- `uncertain_low_top2`: ambiguous nhưng top-2 không đủ tin cậy → từ chối, yêu cầu người xác nhận

---

## K-Fold Cross Validation (K=5)

Để đánh giá độ tin cậy của model, thực hiện Stratified K-Fold với K=5 trên toàn bộ ~2.200 ảnh. Tốc độ train được tối ưu bằng cách copy dataset vào RAM Colab (15–21s/epoch).

| Metric | Mean | Std |
|---|---|---|
| Accuracy | **94.12%** | ±0.41% |
| Macro F1 | **0.9371** | ±0.0048 |
| ECE | 0.0172 | ±0.0032 |

**Per-class F1:**

| Class | Mean | Std |
|---|---|---|
| plastic | 0.9622 | ±0.0208 |
| metal | 0.9678 | ±0.0101 |
| paper | 0.9775 | ±0.0121 |
| bag_other | 0.9190 | ±0.0099 |
| mixed | 0.8591 | ±0.0060 |

Variance thấp (±0.41%) xác nhận model generalise tốt. K-Fold accuracy 94.12% cao hơn single-split (~87–89%) do test set 227 ảnh quá nhỏ, dễ bị variance trong đánh giá đơn lẻ.

---

## Phân tích lỗi

Cặp lỗi `mixed ↔ bag_other` xuất hiện đều qua tất cả các demo và không giảm được bằng regularization hay thay đổi training strategy. Đây là hard ceiling của dataset với nhãn cố định hiện tại.

**Nguyên nhân xác định:**
- Ranh giới thị giác mờ giữa `mixed` và `bag_other` — nhiều ảnh thực tế thuộc cả hai định nghĩa
- Domain shift: ảnh scrape web (bãi rác ngoài trời, bờ biển) không đại diện cho ảnh thùng xe rác thực tế
- Mean top2_prob khi model sai = 0.2773 — model genuinely không phân biệt được 2 class này trong nhiều trường hợp

> **Lưu ý:** Single-split test set chỉ ~227 ảnh nên dễ bị variance. K-Fold (K=5) trên toàn bộ dataset cho kết quả **94.12% ± 0.41%**, xác nhận model generalise tốt hơn so với đánh giá đơn lẻ. `mixed` vẫn là class yếu nhất với F1 0.8591.

---

## Cấu trúc file

```
classfi_rac/
├── demo_1/
│   └── mobilenetv2_trash.h5
├── demo_2/
│   ├── mobilenetv2_trash_demo2_best.keras
│   └── demo2_misclassifications.csv
├── demo_3/
│   ├── mobilenetv2_trash_demo3_best.keras
│   └── demo3_misclassifications.csv
├── demo_4/
│   ├── mobilenetv2_trash_demo4_best.keras
│   └── demo4_misclassifications.csv
├── demo_5/
│   ├── mobilenetv2_trash_demo5_best.keras
│   ├── demo5_calibration_config.json
│   └── demo5_misclassifications.csv
├── demo_5_1/                              ← Best human-assisted model
│   ├── mobilenetv2_trash_demo5_1_best.keras
│   ├── demo5_1_calibration_config.json    ← Chứa T, conf_threshold, margin_threshold
│   ├── demo5_1_predictions.csv
│   └── demo5_1_misclassifications.csv
├── demo_5_2/
│   ├── mobilenetv2_trash_demo5_2_best.keras
│   └── demo5_2_misclassifications.csv
└── smart waste dataset_1/
    └── train/
        ├── plastic/
        ├── metal/
        ├── paper/
        ├── bag_other/
        └── mixed/
```

---

## Môi trường

- Python 3.12, TensorFlow 2.20
- Google Colab GPU T4
- Thư viện: `tensorflow`, `scikit-learn`, `matplotlib`, `numpy`, `pillow`

---

## Ghi chú

- Tốc độ train tối ưu: copy dataset vào RAM Colab trước khi train → ~15–21s/epoch thay vì ~60s/epoch
- Calibration config của Demo 5.1 (`demo5_1_calibration_config.json`) chứa đầy đủ `temperature`, `conf_threshold`, `margin_threshold` để reproduce kết quả inference
- Để deploy trên thiết bị nhúng: convert sang `.tflite` với quantization INT8, kích thước model ~3–4MB
