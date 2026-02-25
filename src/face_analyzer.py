import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
 
class FaceAnalyzer:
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
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def _detect(self, frame, timestamp_ms):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self.face_landmarker.detect_for_video(mp_image, timestamp_ms)

    def is_face_detected(self, frame, timestamp_ms=0):
        result = self._detect(frame, timestamp_ms)
        return len(result.face_landmarks) > 0

    def get_face_blendshapes(self, frame, timestamp_ms=0):
        result = self._detect(frame, timestamp_ms)
        if not result.face_blendshapes:
            return False
        blendshape = result.face_blendshapes[0]
        if not blendshape:
            return False
        return blendshape

    def analyze_face(self, frame, timestamp_ms=0):
        result = self._detect(frame, timestamp_ms)
        if len(result.face_landmarks) == 0:
            return None
        if not result.face_blendshapes or not result.face_blendshapes[0]:
            return None
        blendshapes = result.face_blendshapes[0]

        brow_down_left = 0.0
        brow_down_right = 0.0
        for blendshape in blendshapes:
            if blendshape.category_name == "browDownLeft":
                brow_down_left = blendshape.score
            elif blendshape.category_name == "browDownRight":
                brow_down_right = blendshape.score

        if (brow_down_left + brow_down_right) / 2 > 0.3:
            return "confused"
        return "normal"
    