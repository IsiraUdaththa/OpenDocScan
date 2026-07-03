import itertools
import cv2
import numpy as np
from typing import Optional, Tuple
from PIL import Image

from core.converter import cv_to_pil, pil_to_cv


def auto_crop(image: Image.Image) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """
    Detect and crop the document region from the image using contour detection.

    Returns:
        Cropped PIL image and the document corner points (if found).
    """
    orig = pil_to_cv(image)
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if cv2.contourArea(approx) > 1800:
            return (
                cv_to_pil(four_point_transform(orig, approx.reshape(4, 2))),
                approx.reshape(4, 2),
            )

    return image, None  # fallback if no contour found


def deskew_image(image: Image.Image, delta: int = 1, limit: int = 15) -> Image.Image:
    """
    Detects the dominant angle of skew and rotates the image to deskew it.

    Returns:
        Deskewed PIL image.
    """
    orig = pil_to_cv(image)
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)
    if lines is None:
        return image  # No lines found

    angles = []
    for rho, theta in lines[:, 0]:
        angle = np.rad2deg(theta)
        if angle < 45 or angle > 135:
            angles.append(angle)

    if not angles:
        return image

    # Normalize and average angle
    angles = [a - 180 if a > 90 else a for a in angles]
    avg_angle = np.mean(angles)

    if abs(avg_angle) > limit:
        return image  # Likely incorrect

    # Rotate to deskew
    rotated = rotate_image(orig, -avg_angle)
    return cv_to_pil(rotated)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image around its center."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Orders points as top-left, top-right, bottom-right, bottom-left.
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Applies perspective transform to crop and dewarp document.
    """
    rect = order_points(pts)
    tl, tr, br, bl = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped


##########################################


def warp_document(image, corners, output_size=(800, 1000)):
    """Warp the document given source corners"""
    dst_pts = np.array(
        [
            [0, 0],
            [output_size[0] - 1, 0],
            [output_size[0] - 1, output_size[1] - 1],
            [0, output_size[1] - 1],
        ],
        dtype="float32",
    )

    src_pts = np.array(corners, dtype="float32")

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, output_size)
    return warped


def compute_intersection(line1, line2):
    """Compute intersection of two lines, each defined by 2 points"""
    (x1, y1), (x2, y2) = line1
    (x3, y3), (x4, y4) = line2

    # Line 1 represented as a1x + b1y = c1
    a1, b1 = y2 - y1, x1 - x2
    c1 = a1 * x1 + b1 * y1

    # Line 2 represented as a2x + b2y = c2
    a2, b2 = y4 - y3, x3 - x4
    c2 = a2 * x3 + b2 * y3

    determinant = a1 * b2 - a2 * b1
    if determinant == 0:
        return None  # Lines are parallel
    else:
        x = (b2 * c1 - b1 * c2) / determinant
        y = (a1 * c2 - a2 * c1) / determinant
        return (x, y)


def build_mesh(horizontal_lines, vertical_lines):
    """Build a mesh of intersections between horizontal and vertical lines"""
    mesh = []
    for h in horizontal_lines:
        row = []
        for v in vertical_lines:
            pt = compute_intersection(h, v)
            if pt is not None:
                mesh.append(pt)
    return np.array(mesh)


def order_points(pts):
    """Orders points: TL, TR, BR, BL"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left
    return rect


def find_best_quad(points):
    """Finds the 4-point combination with the largest area"""
    max_area = 0
    best_quad = None
    for combo in itertools.combinations(points.reshape(-1, 2), 4):
        quad = np.array(combo, dtype=np.float32)
        area = cv2.contourArea(quad)
        if area > max_area:
            max_area = area
            best_quad = quad
    return best_quad.reshape(-1, 1, 2)


def get_document_corners_from_mesh(mesh_points):
    """Select 4 corner points from unordered mesh using convex hull"""
    if len(mesh_points) < 4:
        return None

    # Convert mesh to flat list of points
    flat = np.array(mesh_points, dtype=np.float32).reshape(-1, 1, 2)

    # Convex hull
    hull = cv2.convexHull(flat)

    # Approximate polygon to get 4 corners
    epsilon = 0.02 * cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, epsilon, True)

    if len(approx) != 4:
        print("Couldn't find 4 corners; trying largest area quad...")
        approx = find_best_quad(flat)

    # Order points: TL, TR, BR, BL
    corners = order_points(approx.reshape(-1, 2))
    return corners


def detect_lines(gray):
    """Detect lines using HoughLinesP"""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10
    )
    return lines


def classify_lines(lines, angle_threshold=10):
    """Classify lines into horizontal and vertical based on angle"""
    horizontal = []
    vertical = []
    if lines is None:
        return horizontal, vertical

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < angle_threshold:
            horizontal.append(((x1, y1), (x2, y2)))
        elif abs(angle - 90) < angle_threshold or abs(angle + 90) < angle_threshold:
            vertical.append(((x1, y1), (x2, y2)))
    return horizontal, vertical


def auto_deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = detect_lines(gray)
    horizontal, vertical = classify_lines(lines)
    mesh = build_mesh(horizontal, vertical)
    corners = get_document_corners_from_mesh(mesh)
    if corners is not None:
        warped = warp_document(image, corners)
    else:
        print("Dsadas")

    return warped
