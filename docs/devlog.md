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