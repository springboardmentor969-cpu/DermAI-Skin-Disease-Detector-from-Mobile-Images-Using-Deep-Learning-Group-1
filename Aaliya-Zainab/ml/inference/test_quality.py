import cv2

from quality import assess_quality

path = r"..\data\ham10000\HAM10000_images_part_1\ISIC_0024306.jpg"
img = cv2.imread(path)

blurred = cv2.GaussianBlur(img, (31, 31), 0)
dark = (img * 0.2).astype("uint8")
bright = cv2.convertScaleAbs(img, alpha=1.0, beta=150)
small = cv2.resize(img, (120, 90))

for name, im in [("original", img), ("blurred", blurred), ("dark", dark),
                 ("overexposed", bright), ("tiny", small)]:
    print(f"{name:12s}", assess_quality(im))