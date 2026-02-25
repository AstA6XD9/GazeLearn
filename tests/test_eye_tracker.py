import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from src.eye_tracker import EyeTracker

tracker = EyeTracker()

# Ouvrir la webcam (essayer 0, 1, 2 si nécessaire)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam (index 0).")
    print("Essayez de changer l'index: VideoCapture(1) ou VideoCapture(2)")
    sys.exit(1)

print("Webcam ouverte. Placez votre visage face à la caméra.")
print("Appuyez sur 'q' pour quitter.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    timestamp_ms = int(frame_count * 1000 / 30)  # ~30 fps
    position = tracker.get_iris_position(frame, timestamp_ms)
    frame_count += 1

    if position:
        x_left, y_left, x_right, y_right = position
        print(f"Iris gauche: ({x_left}, {y_left}) | Iris droit: ({x_right}, {y_right})")
        # Dessiner un cercle sur chaque iris
        cv2.circle(frame, (x_left, y_left), 5, (0, 255, 0), -1)
        cv2.circle(frame, (x_right, y_right), 5, (0, 255, 0), -1)

    cv2.imshow("GazeLearn - Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()