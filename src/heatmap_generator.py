"""Module de génération des cartes thermiques (heatmaps)."""
import numpy as np
import cv2


class HeatmapGenerator:
    def __init__(self):
        pass

    def generate_heatmap(self, gaze_points, width, height, sigma=20, grayscale=False):
        """Génère une heatmap. Si grayscale=True, retourne une image niveaux de gris
        (0 = pas regardé, 255 = beaucoup regardé) pour superposition sur le document."""
        heatmap = np.zeros((height, width), dtype=np.float64)
        x_grid, y_grid = np.meshgrid(np.arange(width), np.arange(height))
        for x, y, duration in gaze_points:
            if 0 <= x < width and 0 <= y < height:
                gaussian = np.exp(-0.5 * ((x_grid - x)**2 + (y_grid - y)**2) / sigma**2)
                heatmap += gaussian * duration
        heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        if grayscale:
            return heatmap_norm  # 0 = pas regardé, 255 = regardé (même dimensions que le panneau)
        image_bgr = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        return image_bgr
    