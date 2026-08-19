"""
Prototype computer-vision terrain analysis using OpenCV.

This is a simulation/prototype, not a research-grade hazard detector.
It uses classical CV techniques (edge detection, thresholding, Hough
circles, contours) to estimate rocks, craters, and rough terrain from
an uploaded image.
"""

import cv2
import numpy as np


def analyze_terrain_image(image_bgr: np.ndarray) -> dict:
    """
    Run CV analysis on a BGR image (as read by OpenCV/PIL->array).
    Returns a dict with the annotated image and estimated hazard metrics.
    Never raises — falls back to safe defaults if detection fails.
    """
    result = {
        "annotated_image": image_bgr,
        "rock_count": 0,
        "crater_count": 0,
        "obstacle_count": 0,
        "roughness_estimate": 0.0,
        "hazard_density": 0.0,
        "success": False,
    }

    try:
        img = image_bgr.copy()
        h, w = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

        # --- Edge detection (used as a roughness proxy) ---
        edges = cv2.Canny(blurred, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / (h * w)
        roughness_estimate = min(100.0, edge_density * 400)

        # --- Rock detection via contour analysis on threshold map ---
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = max(20, (h * w) * 0.00005)
        max_area = (h * w) * 0.03
        rock_contours = [c for c in contours if min_area < cv2.contourArea(c) < max_area]

        annotated = img.copy()
        for c in rock_contours:
            x, y, cw, ch = cv2.boundingRect(c)
            cv2.rectangle(annotated, (x, y), (x + cw, y + ch), (0, 255, 255), 1)

        # --- Crater detection via Hough Circle Transform ---
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(15, min(h, w) // 15),
            param1=80,
            param2=35,
            minRadius=5,
            maxRadius=min(h, w) // 6,
        )

        crater_count = 0
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            crater_count = len(circles)
            for (cx, cy, r) in circles:
                cv2.circle(annotated, (cx, cy), r, (0, 0, 255), 2)
                cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), 3)

        rock_count = len(rock_contours)
        obstacle_count = rock_count + crater_count

        hazard_density = min(
            100.0,
            ((rock_count * 1.0 + crater_count * 1.5) / max(1, (h * w) / 5000)) * 100,
        )

        result.update(
            {
                "annotated_image": annotated,
                "rock_count": rock_count,
                "crater_count": crater_count,
                "obstacle_count": obstacle_count,
                "roughness_estimate": round(roughness_estimate, 1),
                "hazard_density": round(hazard_density, 1),
                "success": True,
            }
        )

    except Exception:
        # Keep default/fallback values; the app must not crash.
        pass

    return result
