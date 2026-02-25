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
import threading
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

    def _render_pdf_page(self, page_index, target_width=None, target_height=None):
        """Rend une page PDF en image BGR. Taille cible = zone d'affichage, ratio conservé, fond blanc."""
        if self._pdf_doc is None or page_index < 0 or page_index >= len(self._pdf_doc):
            return None
        try:
            import fitz
        except ImportError:
            return None
        page = self._pdf_doc[page_index]
        rect = page.rect
        if target_width and target_height:
            zoom_x = target_width / rect.width
            zoom_y = target_height / rect.height
            zoom = min(zoom_x, zoom_y)
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
        else:
            pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if target_width and target_height:
            h, w = out.shape[:2]
            if w != target_width or h != target_height:
                # Conserver le ratio : placer l'image centrée sur fond blanc (pas d'étirement)
                canvas = np.ones((target_height, target_width, 3), dtype=np.uint8) * 255
                scale = min(target_width / w, target_height / h)
                nw, nh = int(w * scale), int(h * scale)
                resized = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
                y0 = (target_height - nh) // 2
                x0 = (target_width - nw) // 2
                canvas[y0:y0 + nh, x0:x0 + nw] = resized
                out = canvas
        return out

    def _draw_text_wrapped(self, img, text, org, font_scale=0.5, color=(255, 255, 255), thickness=1, max_width=400):
        """Affiche un texte sur plusieurs lignes (supporte les accents avec PIL si disponible)."""
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self._draw_text_wrapped_cv2(img, text, org, font_scale, color, thickness, max_width)
            return
        h, w = img.shape[:2]
        x0, y0 = org[0], org[1]
        font_size = max(14, int(24 * font_scale))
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
            y += int(26 * font_scale)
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
        last_explanation_time_ms = 0  # pour autoriser une ré-explication après un délai
        session_start = time.perf_counter()
        baseline_set_at_frame = None
        # L'explication se déclenche sur : (1) grimace "confused" détectée, OU (2) difficulté de lecture
        # (fixations/régressions/revisites > baseline). Chaque paragraphe peut être ré-expliqué après 30 s.

        if self._pdf_path:
            try:
                import fitz
                self._pdf_doc = fitz.open(self._pdf_path)
            except Exception as e:
                print(f"Impossible d'ouvrir le PDF pour affichage: {e}")
                self._pdf_doc = None

        # Layout : GAUCHE = PDF seul (demi-écran pour le texte), DROITE = cam + explications
        TOTAL_W, TOTAL_H = 1280, 720
        LEFT_W, RIGHT_W = TOTAL_W // 2, TOTAL_W // 2
        CAM_H = 280
        EXPLAIN_H = TOTAL_H - CAM_H
        cap_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Zones par paragraphe : bandes horizontales sur le PDF (1 = haut, 2 = dessous, etc.)
        n_paras = len(self.paragraph_texts)
        if n_paras == 0:
            self.reading_analyzer.paragraph_zones = {"1": (0, 0, LEFT_W, TOTAL_H)}
        else:
            self.reading_analyzer.paragraph_zones = {}
            for i in range(n_paras):
                y0 = i * TOTAL_H // n_paras
                y1 = (i + 1) * TOTAL_H // n_paras
                self.reading_analyzer.paragraph_zones[str(i + 1)] = (0, y0, LEFT_W, y1)

        def map_gaze_to_left(gx, gy):
            """Regard cam -> coords panneau gauche (PDF) = même repère que la heatmap."""
            return (
                int(gx * LEFT_W / max(1, cap_w)),
                int(gy * TOTAL_H / max(1, cap_h)),
            )

        cv2.namedWindow("GazeLearn", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("GazeLearn", TOTAL_W, TOTAL_H)

        explanation_result_holder = [None]
        explanation_pending = False
        last_face_state = "neutral"
        # Paragraphe suivi automatiquement : page courante + temps sur la page (avance toutes les 18 s)
        n_pages_pdf = len(self._pdf_doc) if self._pdf_doc else 1
        paragraphs_per_page = []
        if n_paras > 0 and n_pages_pdf > 0:
            base = n_paras // n_pages_pdf
            extra = n_paras % n_pages_pdf
            idx = 1
            for p in range(n_pages_pdf):
                count = base + (1 if p < extra else 0)
                paragraphs_per_page.append([str(i) for i in range(idx, idx + count)])
                idx += count
        if not paragraphs_per_page:
            paragraphs_per_page = [["1"]]
        paragraph_index_on_page = 0
        last_paragraph_advance_ms = 0
        PARAGRAPH_ADVANCE_SEC = 18
        # Override manuel (touches 1-9, 0) : si l'utilisateur appuie, on utilise son choix pendant 45 s
        user_selected_paragraph = None
        last_key_press_ms = -999999

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                timestamps_ms = int((time.perf_counter() - session_start) * 1000)
                frame_count += 1

                # Paragraphe suivi automatiquement : page + temps sur la page
                page_idx = self._pdf_page_index if self._pdf_doc else 0
                page_idx = min(page_idx, len(paragraphs_per_page) - 1)
                paras_this_page = paragraphs_per_page[page_idx]
                if (timestamps_ms - last_paragraph_advance_ms) >= PARAGRAPH_ADVANCE_SEC * 1000 and paras_this_page:
                    paragraph_index_on_page = min(paragraph_index_on_page + 1, len(paras_this_page) - 1)
                    last_paragraph_advance_ms = timestamps_ms
                auto_paragraph = paras_this_page[paragraph_index_on_page] if paras_this_page else "1"
                # Utiliser le choix manuel (touches 1-9, 0) pendant 45 s, sinon automatique
                if user_selected_paragraph is not None and (timestamps_ms - last_key_press_ms) < 45000:
                    current_paragraph_auto = user_selected_paragraph
                else:
                    current_paragraph_auto = auto_paragraph

                # Réception d'une explication terminée en arrière-plan (cam reste fluide)
                if explanation_result_holder[0] is not None:
                    text_result, para_id = explanation_result_holder[0]
                    explanation_result_holder[0] = None
                    explanation_pending = False
                    last_explanation = text_result
                    last_explanation_paragraph = para_id
                    last_explanation_time_ms = timestamps_ms
                    explained_paragraphs.add(para_id)
                    print(f"Explication pour paragraphe {para_id}: {text_result[:80]}...")

                # Après ~3 s de lecture, enregistrer la baseline
                if baseline_set_at_frame is None and frame_count > 90 and self.reading_analyzer.paragraph_metrics:
                    self.reading_analyzer.set_baseline()
                    baseline_set_at_frame = frame_count
                    print("Baseline enregistrée — détection des difficultés active.")

                position = self.eye_tracker.get_iris_position(frame, timestamps_ms)

                if position:
                    x_left, y_left, x_right, y_right = position
                    gaze_x = (x_left + x_right) // 2
                    gaze_y = (y_left + y_right) // 2
                    gaze_point = map_gaze_to_left(gaze_x, gaze_y)

                    self.reading_analyzer.add_gaze_point(gaze_point, timestamps_ms)
                    # Métriques pour le paragraphe suivi (auto ou choix manuel)
                    zone = self.reading_analyzer.paragraph_zones.get(current_paragraph_auto)
                    if zone:
                        center_para = ((zone[0] + zone[2]) // 2, (zone[1] + zone[3]) // 2)
                        self.reading_analyzer.update_paragraph_metrics(center_para, timestamps_ms)

                    # Analyse visage tous les 3 frames pour garder la cam fluide
                    if frame_count % 3 == 0:
                        face_state = self.face_analyzer.analyze_face(frame, timestamps_ms)
                        if face_state:
                            last_face_state = face_state
                    else:
                        face_state = last_face_state
                    current_paragraph = current_paragraph_auto
                    reading_problem = self.reading_analyzer.should_intervene(current_paragraph, threshold_factor=1.3) if current_paragraph else False
                    face_problem = face_state == "confused"
                    user_has_problem = reading_problem or face_problem

                    # Ré-explication : même paragraphe si grimace confusion OU après 15 s
                    can_re_explain = (
                        current_paragraph in explained_paragraphs
                        and last_explanation_paragraph == current_paragraph
                        and (face_problem or (timestamps_ms - last_explanation_time_ms) > 15000)
                    )
                    if current_paragraph and user_has_problem and (current_paragraph not in explained_paragraphs or can_re_explain) and not explanation_pending:
                        if can_re_explain:
                            explained_paragraphs.discard(current_paragraph)
                        paragraph_text = self.paragraph_texts.get(str(current_paragraph), self.paragraph_texts.get(current_paragraph))
                        if paragraph_text is None:
                            paragraph_text = f"[Paragraphe {current_paragraph} — pas de texte fourni]"
                        explanation_pending = True

                        def explain_worker():
                            try:
                                r = self.text_explainer.explain(paragraph_text)
                                explanation_result_holder[0] = (r, current_paragraph)
                            except Exception as e:
                                explanation_result_holder[0] = (f"Erreur: {e}", current_paragraph)

                        threading.Thread(target=explain_worker, daemon=True).start()

                    gaze_points_for_heatmap.append((gaze_point[0], gaze_point[1], 1))

                    if face_state:
                        color = (0, 0, 255) if face_state == "confused" else (0, 255, 0)
                        cv2.putText(frame, face_state, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
                    # Cercle du regard sur la cam (en coords cam)
                    cv2.circle(frame, (gaze_x, gaze_y), 5, (0, 255, 0), -1)

                else:
                    self.reading_analyzer.add_gaze_point(None, timestamps_ms)

                # --- Panneau GAUCHE : PDF seul (demi-écran pour le texte, bien lisible) ---
                left_panel = np.zeros((TOTAL_H, LEFT_W, 3), dtype=np.uint8)
                left_panel[:] = (255, 255, 255)
                if self._pdf_doc is not None:
                    pdf_img = self._render_pdf_page(self._pdf_page_index, target_width=LEFT_W, target_height=TOTAL_H)
                    if pdf_img is not None:
                        left_panel[:, :] = pdf_img
                    n_pages = len(self._pdf_doc)
                    cv2.rectangle(left_panel, (8, 4), (LEFT_W - 8, 34), (255, 255, 255), -1)
                    cv2.putText(left_panel, f"Page {self._pdf_page_index + 1}/{n_pages}  [n] suivant  [p] precedent  [h] heatmap  [q] quitter", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
                else:
                    self._draw_text_wrapped(left_panel, "Aucun document. Relancez et choisissez un PDF pour afficher le texte ici.", (24, TOTAL_H // 2 - 20), font_scale=0.7, color=(80, 80, 80), max_width=LEFT_W - 48)

                # --- Panneau DROITE : cam en haut, explications en bas ---
                right_panel = np.zeros((TOTAL_H, RIGHT_W, 3), dtype=np.uint8)
                right_panel[:] = (252, 250, 245)
                cam_small = cv2.resize(frame, (RIGHT_W, CAM_H))
                right_panel[:CAM_H, :] = cam_small
                cv2.putText(right_panel, "[h] Heatmap  [q] Quitter", (RIGHT_W - 220, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.rectangle(right_panel, (0, CAM_H), (RIGHT_W, TOTAL_H), (252, 250, 245), -1)
                cv2.rectangle(right_panel, (16, CAM_H + 8), (RIGHT_W - 16, TOTAL_H - 8), (220, 218, 210), 1)
                # Paragraphe suivi automatiquement (page + temps) ou manuel (touches 1-9, 0 pendant 45 s)
                cv2.putText(right_panel, f"Paragraphe lu : {current_paragraph_auto}  (auto: page + temps | 1-9, 0=10 pour forcer)", (24, CAM_H + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 120), 1)
                if last_explanation:
                    title = f"Explication (parag. {last_explanation_paragraph})"
                    cv2.putText(right_panel, title, (24, CAM_H + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 80, 180), 2)
                    display_text = last_explanation
                    self._draw_text_wrapped(right_panel, display_text, (24, CAM_H + 76), font_scale=0.72, color=(30, 30, 30), max_width=RIGHT_W - 48)
                else:
                    cv2.putText(right_panel, "Explications", (24, CAM_H + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 100, 100), 2)
                    self._draw_text_wrapped(right_panel, "Le paragraphe est suivi automatiquement (page affichee + temps). Confusion ou relecture declenchent une explication. Touches 1-9, 0 pour forcer un paragraphe pendant 45 s.", (24, CAM_H + 76), font_scale=0.55, color=(80, 80, 80), max_width=RIGHT_W - 48)

                full_image = np.hstack([left_panel, right_panel])
                cv2.imshow("GazeLearn", full_image)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                # Touches 1-9, 0 (= paragraphe 10) : override manuel (paragraphe suivi pendant 45 s) + demander une explication
                if ord("0") <= key <= ord("9"):
                    digit = key - ord("0")
                    user_selected_paragraph = "10" if digit == 0 else str(digit)
                    last_key_press_ms = timestamps_ms
                    para_id = user_selected_paragraph
                    if para_id in self.paragraph_texts and not explanation_pending:
                        paragraph_text = self.paragraph_texts.get(para_id)
                        if paragraph_text:
                            explanation_pending = True
                            def explain_worker():
                                try:
                                    r = self.text_explainer.explain(paragraph_text)
                                    explanation_result_holder[0] = (r, para_id)
                                except Exception as e:
                                    explanation_result_holder[0] = (f"Erreur: {e}", para_id)
                            threading.Thread(target=explain_worker, daemon=True).start()
                # Touche [h] : heatmap même dimensions que le PDF (panneau gauche), superposée
                if key == ord("h") and gaze_points_for_heatmap:
                    heat_gray = self.heatmap_generator.generate_heatmap(gaze_points_for_heatmap, LEFT_W, TOTAL_H, sigma=45, grayscale=True)
                    heat_3ch = np.repeat(heat_gray[:, :, np.newaxis], 3, axis=2)
                    # Zones regardées = assombries ; zones pas regardées = restent claires (lisibles)
                    blend = (left_panel.astype(np.float32) * (1.0 - 0.6 * (heat_3ch.astype(np.float32) / 255.0))).clip(0, 255).astype(np.uint8)
                    cv2.namedWindow("Heatmap (regard)", cv2.WINDOW_NORMAL)
                    cv2.imshow("Heatmap (regard)", blend)
                    cv2.waitKey(4000)
                    cv2.destroyWindow("Heatmap (regard)")
                if self._pdf_doc is not None:
                    if key == ord("n") and self._pdf_page_index < len(self._pdf_doc) - 1:
                        self._pdf_page_index += 1
                        paragraph_index_on_page = 0
                        last_paragraph_advance_ms = timestamps_ms
                    elif key == ord("p") and self._pdf_page_index > 0:
                        self._pdf_page_index -= 1
                        paragraph_index_on_page = 0
                        last_paragraph_advance_ms = timestamps_ms

            # À la sortie : heatmap même dimensions que le PDF (LEFT_W x TOTAL_H), superposée
            if gaze_points_for_heatmap:
                heat_gray = self.heatmap_generator.generate_heatmap(gaze_points_for_heatmap, LEFT_W, TOTAL_H, sigma=45, grayscale=True)
                left_final = np.ones((TOTAL_H, LEFT_W, 3), dtype=np.uint8) * 255
                if self._pdf_doc is not None:
                    pdf_img = self._render_pdf_page(self._pdf_page_index, target_width=LEFT_W, target_height=TOTAL_H)
                    if pdf_img is not None:
                        left_final[:, :] = pdf_img
                heat_3ch = np.repeat(heat_gray[:, :, np.newaxis], 3, axis=2)
                left_with_heat = (left_final.astype(np.float32) * (1.0 - 0.6 * (heat_3ch.astype(np.float32) / 255.0))).clip(0, 255).astype(np.uint8)
                cv2.imwrite("heatmap_session.png", left_with_heat)
                print("Heatmap sauvegardee dans heatmap_session.png")
                cv2.namedWindow("Heatmap (regard) - session", cv2.WINDOW_NORMAL)
                cv2.imshow("Heatmap (regard) - session", left_with_heat)
                print("Zones sombres = regardees | zones claires = pas regardees. Touche pour quitter.")
                cv2.waitKey(0)
                cv2.destroyWindow("Heatmap (regard) - session")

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
