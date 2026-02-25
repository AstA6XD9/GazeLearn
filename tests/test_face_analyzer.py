import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from src.face_analyzer import FaceAnalyzer

analyzer = FaceAnalyzer()

# Ouvrir la webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam (index 0).")
    print("Essayez de changer l'index: VideoCapture(1) ou VideoCapture(2)")
    sys.exit(1)

print("Webcam ouverte. Placez votre visage face à la caméra.")
print("Froncez les sourcils pour tester la détection de confusion.")
print("Appuyez sur 'q' pour quitter.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    timestamp_ms = int(frame_count * 1000 / 30)  # ~30 fps
    state = analyzer.analyze_face(frame, timestamp_ms)
    frame_count += 1

    if state:
        print(f"État détecté: {state}")
        color = (0, 0, 255) if state == "confused" else (0, 255, 0)
        cv2.putText(frame, state, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    else:
        cv2.putText(frame, "Aucun visage", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (128, 128, 128), 3)

    cv2.imshow("GazeLearn - Test FaceAnalyzer", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
