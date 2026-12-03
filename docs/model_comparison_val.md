# Model comparison (validation set, 1431 images)

| model | accuracy | balanced_acc | macro_f1 | mcc | macro_auc_ovr | mel_sensitivity | mel_specificity | mel_precision |
|---|---|---|---|---|---|---|---|---|
| resnet50 | 0.82 | 0.726 | 0.714 | 0.676 | 0.962 | 0.698 | 0.924 | 0.534 |
| efficientnet_b0 | 0.827 | 0.722 | 0.727 | 0.676 | 0.965 | 0.629 | 0.935 | 0.546 |
| mobilenetv3_large_100 | 0.815 | 0.708 | 0.698 | 0.668 | 0.963 | 0.635 | 0.933 | 0.543 |
| ensemble (resnet50 + efficientnet_b0) | 0.85 | 0.769 | 0.771 | 0.721 | 0.972 | 0.673 | 0.942 | 0.591 |

## Per-class recall

| model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| resnet50 | 0.681 | 0.716 | 0.726 | 0.438 | 0.698 | 0.874 | 0.95 |
| efficientnet_b0 | 0.574 | 0.77 | 0.694 | 0.688 | 0.629 | 0.902 | 0.8 |
| mobilenetv3_large_100 | 0.553 | 0.824 | 0.758 | 0.562 | 0.635 | 0.872 | 0.75 |
| ensemble (resnet50 + efficientnet_b0) | 0.723 | 0.811 | 0.739 | 0.625 | 0.673 | 0.91 | 0.9 |

Test set not used. Selection rule: highest macro F1 on validation, with melanoma sensitivity reported alongside.
