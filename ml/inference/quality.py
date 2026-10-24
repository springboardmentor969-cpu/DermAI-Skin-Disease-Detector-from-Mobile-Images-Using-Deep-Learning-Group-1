import cv2


def assess_quality(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    problems = []
    if min(h, w) < 224:
        problems.append("low resolution")
    if blur < 50:
        problems.append("blurry")
    if brightness < 50:
        problems.append("too dark")
    if brightness > 220:
        problems.append("overexposed")
    if contrast < 20:
        problems.append("low contrast")

    if not problems:
        label = "good"
    elif len(problems) == 1:
        label = "acceptable"
    else:
        label = "poor"

    return {"label": label, "blur": round(blur, 1),
            "brightness": round(brightness, 1), "contrast": round(contrast, 1),
            "width": w, "height": h, "problems": problems}