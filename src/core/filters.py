import cv2
import numpy as np


def enhance(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def brighten(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = cv2.equalizeHist(v)
    bright = cv2.merge((h, s, v))
    return cv2.cvtColor(bright, cv2.COLOR_HSV2BGR)


def bw(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def saturation_boost(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.equalizeHist(s)
    result = cv2.merge((h, s, v))
    return cv2.cvtColor(result, cv2.COLOR_HSV2BGR)


def economy(image: np.ndarray) -> np.ndarray:
    small = cv2.resize(image, (0, 0), fx=0.5, fy=0.5)
    return cv2.resize(
        small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )


def otsu(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, threshed = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(threshed, cv2.COLOR_GRAY2BGR)


def gaussian_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (5, 5), 0)


def median_blur(image: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(image, 5)


def bilateral(image: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)


def edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edged = cv2.Canny(gray, 100, 200)
    return cv2.cvtColor(edged, cv2.COLOR_GRAY2BGR)


def sharpen(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)


def invert(image: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(image)


def sepia(image: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]]
    )
    sepia_img = cv2.transform(image, kernel)
    return np.clip(sepia_img, 0, 255).astype(np.uint8)


def pencil_sketch(image):
    gray, sketch = cv2.pencilSketch(image, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return sketch


def cartoon(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
    )
    color = cv2.bilateralFilter(image, 9, 300, 300)
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return cartoon


def custom(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # sharpen image
    sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
    sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)

    # apply adaptive threshold to get black and white effect
    thresh = cv2.adaptiveThreshold(
        sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 15
    )

    return thresh


def custom2(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(3, 3))

    cl1 = clahe.apply(gray)

    # sharpen image
    sharpen = cv2.GaussianBlur(cl1, (0, 0), 3)
    sharpen = cv2.addWeighted(cl1, 1.5, sharpen, -0.5, 0)
    #
    # # apply adaptive threshold to get black and white effect
    thresh = cv2.adaptiveThreshold(
        sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 15
    )

    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def custom3(image: np.ndarray) -> np.ndarray:
    # Convert image to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Split the LAB image to different channels
    l, a, b = cv2.split(lab)

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L-channel
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    # Merge the enhanced L-channel back with a and b channels
    lab_enhanced = cv2.merge((l_enhanced, a, b))

    # Convert LAB back to BGR color space
    enhanced_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_image


def dilation_and_erosion(image: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    # opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    # opening = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    # opening = cv2.erode(image,kernel,iterations = 1)
    # kernel = np.ones((3, 3), np.uint8)

    # opening = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)

    return opening


def compute_local_mean_std(img, window_size):
    """Compute local mean and std using OpenCV box filters."""
    mean = cv2.boxFilter(img, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    sqmean = cv2.boxFilter(img**2, ddepth=cv2.CV_32F, ksize=(window_size, window_size))
    std = cv2.sqrt(sqmean - mean**2)
    return mean, std


def niblack_threshold(img, window_size=15, k=-0.2):
    mean, std = compute_local_mean_std(img, window_size)
    thresh = mean + k * std
    return (img > thresh).astype(np.uint8) * 255


def sauvola_threshold(img, window_size=15, k=0.5, R=128):
    mean, std = compute_local_mean_std(img, window_size)
    thresh = mean * (1 + k * ((std / R) - 1))
    return (img > thresh).astype(np.uint8) * 255


def wolf_jolion_threshold(img, window_size=15, k=0.5):
    mean, std = compute_local_mean_std(img, window_size)
    min_I = np.min(img)
    max_std = np.max(std)
    thresh = mean - k * (1 - std / max_std) * (mean - min_I)
    return (img > thresh).astype(np.uint8) * 255


def customfilter(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    img = l.astype(np.float32)

    thresh = wolf_jolion_threshold(img, window_size=5, k=0.2)

    hue = np.arctan2(b.astype(np.float32), a.astype(np.float32))  # in radians
    hue_enhancement = np.abs(np.sin(hue))  # Example modulation function

    l_enhanced = np.clip(thresh * hue_enhancement * 1.6, 0, 255).astype(np.uint8)

    lab_enhanced = cv2.merge((l_enhanced, a, b))
    enhanced_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_image
