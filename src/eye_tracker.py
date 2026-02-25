"""Module de suivi du regard (eye tracking)."""
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


class EyeTracker:
    """Suivi des iris avec MediaPipe Face Landmarker."""

    LEFT_IRIS_IDX = [474, 475, 476, 477]
    RIGHT_IRIS_IDX = [469, 470, 471, 472]

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Path(__file__).resolve().parent.parent / "face_landmarker.task"
        model_path = str(model_path)

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def is_face_detected(self, frame, timestamp_ms=0):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
        return len(result.face_landmarks) > 0

    def get_iris_position(self, frame, timestamp_ms=0):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        h, w = frame.shape[:2]

        if len(landmarks) < 478:
            return None

        x_left = np.mean([landmarks[i].x * w for i in self.LEFT_IRIS_IDX])
        y_left = np.mean([landmarks[i].y * h for i in self.LEFT_IRIS_IDX])
        x_right = np.mean([landmarks[i].x * w for i in self.RIGHT_IRIS_IDX])
        y_right = np.mean([landmarks[i].y * h for i in self.RIGHT_IRIS_IDX])
        return int(x_left), int(y_left), int(x_right), int(y_right)
