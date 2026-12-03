import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset import HAM10000Dataset

transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

if __name__ == "__main__":
    ds = HAM10000Dataset("../data/train.csv", "../data/ham10000", transform)
    print("samples:", len(ds))
    image, label = ds[0]
    print(image.shape, image.dtype, label)