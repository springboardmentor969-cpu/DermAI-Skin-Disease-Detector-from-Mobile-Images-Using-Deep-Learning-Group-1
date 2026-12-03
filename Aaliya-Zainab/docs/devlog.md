# DermAI dev log

## 24 Oct 2026: ResNet50 baseline

- Dataset: HAM10000, 10,015 images, 7 classes
- Split: StratifiedGroupKFold by lesion_id (7153 / 1431 / 1431), seed 42
  - A plain grouped split left only 7 `df` images in test, so I switched
- Model: ResNet50 (ImageNet pretrained, timm), 224px
- Training: 15 epochs, batch 32, lr 3e-4, AdamW, cosine schedule,
  class-weighted cross-entropy, mixed precision
- Result on val: macro F1 0.714, balanced accuracy 0.726,
  melanoma sensitivity 0.698
- Observations:
  - 31 melanomas were predicted as nevus (dangerous miss)
  - 70 nevi were predicted as melanoma (false alarms)
  - `df` is weak (recall 0.44), but val has only 16 images
- Next: train EfficientNet-B0 and MobileNetV3 and compare
- EfficientNet-B0 val: macro F1 0.727, bal acc 0.722, mel sensitivity 0.629
  (40 mel predicted as nv). Comparable to ResNet50 overall; the F1 gain is
  mostly from `df` (16 val images), so not significant. Different error
  profile: fewer false mel alarms, more missed melanomas.
- Plan: ensemble + threshold tuning on val for melanoma; try higher resolution.
## Ensemble + threshold tuning (val)
- Averaged softmax of ResNet50 + EfficientNet-B0: macro F1 0.771,
  balanced acc 0.769 (single models 0.714 / 0.727)
- mel threshold sweep: t=0.5 sens 0.673 / 74 false alarms;
  t=0.15 sens 0.824 / 228; t=0.10 sens 0.868 / 287
- Trade-off: ~7 extra false alarms per extra melanoma at the low end
- Not reached: sens 0.85-0.90 goal. Next: more models, higher resolution,
  calibration
- Operating-point rule (to be fixed before test): TBD
## Milestone 2 summary
- Image quality: Laplacian blur, brightness, contrast, resolution; thresholds
  calibrated on 200 real images plus synthetic degradations; poor images rejected on upload.
- Lesion detection: baseline (Otsu + central contour, ignores border-touching blobs).
  11/21 correct, 4 partial, 6 not found, 0 wrong outlines on held-out demo images.
  Shown in the result card. Not yet used as the classifier input. U-Net planned.
- Classification: ResNet50, EfficientNet-B0, MobileNetV3-Large, ensemble. Tables in
  docs/model_comparison_val.md.
- Selection rule (fixed before touching test): highest macro F1 on validation,
  with melanoma sensitivity and false alarms reported alongside. Selected:
  ensemble of ResNet50 + EfficientNet-B0 (val macro F1 0.771).
- Test set not used yet.