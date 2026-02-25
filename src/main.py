"""Point d'entrée principal de l'application GazeLearn."""
import os
import sys
from pathlib import Path

# Permet de lancer depuis la racine (python -m src.main) ou depuis src/ (python main.py)
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


def _load_dotenv():
    """Charge les variables du fichier .env à la racine du projet (ex: GROQ_API_KEY=ta_cle)."""
    env_file = _root / ".env"
    if not env_file.exists():
        return
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key:
                    os.environ[key] = value


import json
import re
import time

import cv2
import numpy as np

from src.reading_analyzer import ReadingAnalyzer
from src.heatmap_generator import HeatmapGenerator
from src.face_analyzer import FaceAnalyzer
from src.eye_tracker import EyeTracker
from src.text_explainer import TextExplainer


def _load_paragraphs_from_pdf(pdf_path):
    """Extrait le texte d'un PDF et le découpe en paragraphes. Retourne un dict {"1": "...", "2": "...", ...}."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("Pour charger un PDF, installez PyMuPDF: pip install pymupdf")
        return {}
    path = Path(pdf_path)
    if not path.exists():
        print(f"Fichier PDF introuvable: {pdf_path}")
        return {}
    doc = fitz.open(path)
    all_paragraphs = []
    for page in doc:
        text = page.get_text()
        # Découper par blocs séparés par au moins une ligne vide
        blocks = re.split(r"\n\s*\n", text.strip())
        for block in blocks:
            block = block.strip().replace("\n", " ")
            if block:
                all_paragraphs.append(block)
    doc.close()
    return {str(i + 1): p for i, p in enumerate(all_paragraphs)}


def _ask_document_path():
    """Ouvre une boîte de dialogue pour choisir un fichier PDF ou JSON sur le PC. Retourne le chemin ou None si annulé."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choisir un document (PDF ou JSON)",
        filetypes=[
            ("PDF", "*.pdf"),
            ("JSON", "*.json"),
            ("Tous les fichiers", "*.*"),
        ],
    )
    root.destroy()
    return path if path else None


class GazeLearn:
    def __init__(self, paragraph_texts=None, paragraph_texts_path=None):
        self.reading_analyzer = ReadingAnalyzer()
        self.heatmap_generator = HeatmapGenerator()
        self.face_analyzer = FaceAnalyzer()
        self.eye_tracker = EyeTracker()
        self.text_explainer = TextExplainer()
        self.paragraph_texts = self._load_paragraph_texts(paragraph_texts, paragraph_texts_path)
        self._pdf_path = self._resolve_pdf_path(paragraph_texts_path)
        self._pdf_doc = None
        self._pdf_page_index = 0
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Erreur: Impossible d'ouvrir la webcam (index 0).")
            print("Essayez de changer l'index: VideoCapture(1) ou VideoCapture(2)")
            sys.exit(1)

    def _load_paragraph_texts(self, paragraph_texts, paragraph_texts_path):
        if paragraph_texts is not None:
            return paragraph_texts
        if paragraph_texts_path is None:
            return {}
        path = Path(paragraph_texts_path)
        if not path.exists() and not path.is_absolute():
            path = _root / paragraph_texts_path
        if not path.exists():
            print(f"Attention: fichier {paragraph_texts_path} introuvable. Pas de texte de paragraphes.")
            return {}
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return _load_paragraphs_from_pdf(path)
        if suffix == ".json":
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        print(f"Format non supporté: {suffix}. Utilisez .pdf ou .json")
        return {}

    def _resolve_pdf_path(self, paragraph_texts_path):
        """Retourne le chemin absolu du PDF si le document chargé est un PDF, sinon None."""
        if not paragraph_texts_path or Path(paragraph_texts_path).suffix.lower() != ".pdf":
            return None
        path = Path(paragraph_texts_path)
        if not path.exists() and not path.is_absolute():
            path = _root / paragraph_texts_path
        return str(path) if path.exists() else None

    def _render_pdf_page(self, page_index):
        """Rend une page PDF en image BGR pour cv2.imshow. Retourne None si indisponible."""
        if self._pdf_doc is None or page_index < 0 or page_index >= len(self._pdf_doc):
            return None
        try:
            import fitz
        except ImportError:
            return None
        page = self._pdf_doc[page_index]
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)  # x2 pour lisibilité
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def _draw_text_wrapped(self, img, text, org, font_scale=0.5, color=(255, 255, 255), thickness=1, max_width=400):
        """Affiche un texte sur plusieurs lignes (supporte les accents avec PIL si disponible)."""
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self._draw_text_wrapped_cv2(img, text, org, font_scale, color, thickness, max_width)
            return
        h, w = img.shape[:2]
        x0, y0 = org[0], org[1]
        font_size = max(12, int(20 * font_scale))
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
            except Exception:
                font = ImageFont.load_default()
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        words = text.split()
        lines = []
        line = ""
        for w in words:
            try:
                b = draw.textbbox((0, 0), line + " " + w, font=font)
                tw = b[2] - b[0]
            except AttributeError:
                tw = len((line + " " + w).encode("utf-8")) * font_size // 2
            if tw > max_width and line:
                lines.append(line.strip())
                line = w
            else:
                line = line + " " + w if line else w
        if line:
            lines.append(line)
        y = y0
        for ln in lines:
            draw.text((x0, y), ln, font=font, fill=(color[2], color[1], color[0]))
            y += int(22 * font_scale)
        img[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _draw_text_wrapped_cv2(self, img, text, org, font_scale=0.5, color=(255, 255, 255), thickness=1, max_width=400):
        """Fallback: affichage OpenCV (accents remplaces)."""
        acc = {"é": "e", "è": "e", "ê": "e", "à": "a", "â": "a", "ù": "u", "û": "u", "ô": "o", "î": "i", "ï": "i", "ç": "c", "—": "-", "’": "'"}
        for a, b in acc.items():
            text = text.replace(a, b)
        font = cv2.FONT_HERSHEY_SIMPLEX
        words = text.split()
        lines = []
        line = ""
        for w in words:
            (tw, _), _ = cv2.getTextSize(line + " " + w, font, font_scale, thickness)
            if tw > max_width and line:
                lines.append(line.strip())
                line = w
            else:
                line = line + " " + w if line else w
        if line:
            lines.append(line)
        y = org[1]
        for ln in lines:
            cv2.putText(img, ln, (org[0], y), font, font_scale, color, thickness)
            y += int(25 * font_scale)

    def run(self):
        frame_count = 0
        gaze_points_for_heatmap = []
        explained_paragraphs = set()
        last_explanation = None
        last_explanation_paragraph = None
        session_start = time.perf_counter()
        baseline_set_at_frame = None

        if self._pdf_path:
            try:
                import fitz
                self._pdf_doc = fitz.open(self._pdf_path)
            except Exception as e:
                print(f"Impossible d'ouvrir le PDF pour affichage: {e}")
                self._pdf_doc = None

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                timestamps_ms = int((time.perf_counter() - session_start) * 1000)
                frame_count += 1

                # Définir une zone "paragraphe 1" = toute la frame (pour que la détection fonctionne)
                if not self.reading_analyzer.paragraph_zones:
                    h, w = frame.shape[:2]
                    self.reading_analyzer.paragraph_zones = {"1": (0, 0, w, h)}

                # Après ~3 s de lecture, enregistrer la baseline (pour détecter ensuite les difficultés)
                if baseline_set_at_frame is None and frame_count > 90 and self.reading_analyzer.paragraph_metrics:
                    self.reading_analyzer.set_baseline()
                    baseline_set_at_frame = frame_count
                    print("Baseline enregistrée — la détection des difficultés est active.")

                position = self.eye_tracker.get_iris_position(frame, timestamps_ms)

                if position:
                    x_left, y_left, x_right, y_right = position

                    gaze_x = (x_left + x_right) // 2
                    gaze_y = (y_left + y_right) // 2
                    gaze_point = (gaze_x, gaze_y)

                    self.reading_analyzer.add_gaze_point(gaze_point, timestamps_ms)
                    self.reading_analyzer.update_paragraph_metrics(gaze_point, timestamps_ms)

                    face_state = self.face_analyzer.analyze_face(frame, timestamps_ms)
                    current_paragraph = self.reading_analyzer.get_current_paragraph(gaze_point)
                    reading_problem = self.reading_analyzer.should_intervene(current_paragraph) if current_paragraph else False
                    face_problem = face_state == "confused"
                    user_has_problem = reading_problem or face_problem

                    if current_paragraph and current_paragraph not in explained_paragraphs and user_has_problem:
                        paragraph_text = self.paragraph_texts.get(
                            str(current_paragraph),
                            self.paragraph_texts.get(current_paragraph),
                        )
                        if paragraph_text is None:
                            paragraph_text = f"[Paragraphe {current_paragraph} — pas de texte fourni]"
                        try:
                            explanation = self.text_explainer.explain(paragraph_text)
                            last_explanation = explanation
                            last_explanation_paragraph = current_paragraph
                            explained_paragraphs.add(current_paragraph)
                            print(f"Explication pour paragraphe {current_paragraph}: {explanation}")
                        except Exception as e:
                            print(f"Erreur explication: {e}")

                    gaze_points_for_heatmap.append((gaze_x, gaze_y, 1))

                    if face_state:
                        color = (0, 0, 255) if face_state == "confused" else (0, 255, 0)
                        cv2.putText(frame, face_state, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
                    cv2.circle(frame, (gaze_x, gaze_y), 5, (0, 255, 0), -1)

                else:
                    self.reading_analyzer.add_gaze_point(None, timestamps_ms)

                # Afficher la dernière explication à l'écran
                if last_explanation:
                    overlay = frame.copy()
                    h, w = frame.shape[:2]
                    cv2.rectangle(overlay, (10, h - 180), (w - 10, h - 10), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                    cv2.putText(frame, f"Explication (parag. {last_explanation_paragraph}):", (20, h - 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                    self._draw_text_wrapped(frame, last_explanation[:400] + ("..." if len(last_explanation) > 400 else ""), (20, h - 140), font_scale=0.45, color=(255, 255, 255), max_width=w - 40)

                cv2.imshow("GazeLearn", frame)

                if self._pdf_doc is not None:
                    pdf_img = self._render_pdf_page(self._pdf_page_index)
                    if pdf_img is not None:
                        n_pages = len(self._pdf_doc)
                        cv2.putText(
                            pdf_img, f"Page {self._pdf_page_index + 1}/{n_pages}  [n] suivant  [p] precedent",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2,
                        )
                        cv2.imshow("Document - PDF", pdf_img)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if self._pdf_doc is not None:
                    if key == ord("n") and self._pdf_page_index < len(self._pdf_doc) - 1:
                        self._pdf_page_index += 1
                    elif key == ord("p") and self._pdf_page_index > 0:
                        self._pdf_page_index -= 1

            if gaze_points_for_heatmap:
                h, w = frame.shape[:2]
                heatmap = self.heatmap_generator.generate_heatmap(gaze_points_for_heatmap, w, h)
                cv2.imwrite("heatmap_session.png", heatmap)
                print("Heatmap sauvegardée dans heatmap_session.png")

        finally:
            self.cap.release()
            if self._pdf_doc is not None:
                self._pdf_doc.close()
                self._pdf_doc = None
            cv2.destroyAllWindows()


if __name__ == "__main__":
    _load_dotenv()  # Charge .env (GROQ_API_KEY) pour activer les explications Groq

    # Au lancement : boîte de dialogue pour importer un fichier depuis ton PC (PDF ou JSON).
    # Si tu annules, l'app démarre sans document.
    chosen_path = _ask_document_path()
    if chosen_path:
        print(f"Document importé : {chosen_path}")
    app = GazeLearn(paragraph_texts_path=chosen_path)

    # Pour que get_current_paragraph retourne un id, définir des zones à l'écran, ex. :
    # app.reading_analyzer.paragraph_zones = {"1": (0, 0, 1920, 1080)}

    app.run()
