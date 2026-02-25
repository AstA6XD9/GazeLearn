"""Module d'analyse de la lecture."""
import collections

import numpy as np

class ReadingAnalyzer:
    def __init__(self):
        self.gaze_history = collections.deque(maxlen=300)
        self.paragraph_zones = {}
        self.user_baseline = None
        self._baseline_score = None
        self.fixations = []
        self.regressions_x = 0
        self.regressions_y = 0
        self.paragraph_metrics = {}
        self.revisits = 0
        self._last_timestamp = None
        self._in_fixation_prev = False



    def add_gaze_point(self, gaze_point, timestamp):
        self.gaze_history.append((gaze_point, timestamp))

    def _valid_gaze_points(self):
        """Yield (gaze_point, timestamp) for entries where gaze_point is not None."""
        for p in self.gaze_history:
            if p[0] is not None:
                yield p

    def detect_fixation(self):
        valid = list(self._valid_gaze_points())
        if len(valid) < 10:
            return None

        points = np.array([p[0] for p in valid])
        timestamps = [p[1] for p in valid]

        center = np.mean(points, axis=0)
        distances = [np.linalg.norm(p - center) for p in points]
        duration = timestamps[-1] - timestamps[0]

        if max(distances) < 30 and duration > 0.15:
            return {"center": center, "duration": duration}
        return None

    def detect_regression_x(self, gaze_point, threshold=40):
        valid = list(self._valid_gaze_points())
        if len(valid) < 2:
            return False
        last_point = valid[-1][0]
        dx = gaze_point[0] - last_point[0]
        if dx < -threshold:
            self.regressions_x += 1
            return True
        return False

    def detect_regression_y(self, gaze_point, threshold=40):
        valid = list(self._valid_gaze_points())
        if len(valid) < 2:
            return False
        last_point = valid[-1][0]
        dy = gaze_point[1] - last_point[1]
        if dy < -threshold:
            self.regressions_y += 1
            return True
        return False

    def detect_revisits(self, gaze_point, threshold=150):
        valid = list(self._valid_gaze_points())
        if len(valid) < 2:
            return False
        last_point = valid[-1][0]
        dy = gaze_point[1] - last_point[1]
        if dy < -threshold:
            self.revisits += 1
            return True


    def get_current_paragraph(self, gaze_point):
        x, y = gaze_point
        for paragraph_id, zone in self.paragraph_zones.items():
            if zone[0] < x < zone[2] and zone[1] < y < zone[3]:
                return paragraph_id
        return None

    def update_paragraph_metrics(self, gaze_point, timestamp):
        current_paragraph = self.get_current_paragraph(gaze_point)

        if current_paragraph is not None and current_paragraph not in self.paragraph_metrics:
            self.paragraph_metrics[current_paragraph] = {
                "fixations": 0,
                "regressions": 0,
                "revisits": 0,
                "duration": 0.0,
            }

        # Durée : temps passé dans le paragraphe courant depuis la dernière frame
        if self._last_timestamp is not None and current_paragraph is not None:
            self.paragraph_metrics[current_paragraph]["duration"] += timestamp - self._last_timestamp
        self._last_timestamp = timestamp

        # Fixation : compter une seule fois par épisode de fixation (transition non-fixation → fixation)
        fixation = self.detect_fixation()
        is_fixation_now = fixation is not None
        if is_fixation_now and not self._in_fixation_prev and current_paragraph is not None:
            self.paragraph_metrics[current_paragraph]["fixations"] += 1
        self._in_fixation_prev = is_fixation_now

        # Régressions (x ou y)
        if self.detect_regression_x(gaze_point) and current_paragraph is not None:
            self.paragraph_metrics[current_paragraph]["regressions"] += 1
        if self.detect_regression_y(gaze_point) and current_paragraph is not None:
            self.paragraph_metrics[current_paragraph]["regressions"] += 1

        # Revisites
        if self.detect_revisits(gaze_point) and current_paragraph is not None:
            self.paragraph_metrics[current_paragraph]["revisits"] += 1

    def compute_score(self, paragraph_id):
        if paragraph_id not in self.paragraph_metrics:
            return 0
        metrics = self.paragraph_metrics[paragraph_id]
        fixations_count = metrics.get("fixations", 0)
        regressions_count = metrics.get("regressions", 0)
        duration = metrics.get("duration", 0)
        return 1.0 * fixations_count + 2.0 * regressions_count + 5.0 * duration

    def set_baseline(self):
        if not self.paragraph_metrics:
            return
        total_fixations = 0
        total_regressions = 0
        total_duration = 0
        for metrics in self.paragraph_metrics.values():
            total_fixations += metrics.get("fixations", 0)
            total_regressions += metrics.get("regressions", 0)
            total_duration += metrics.get("duration", 0)
        n = len(self.paragraph_metrics)
        self.user_baseline = {
            "fixations": total_fixations / n,
            "regressions": total_regressions / n,
            "duration": total_duration / n,
        }
        # Store average baseline score for comparison in should_intervene
        self._baseline_score = (
            1.0 * (total_fixations / n)
            + 2.0 * (total_regressions / n)
            + 5.0 * (total_duration / n)
        )

    def should_intervene(self, paragraph_id, threshold_factor=1.5):
        if self.user_baseline is None or self._baseline_score is None:
            return False
        current_score = self.compute_score(paragraph_id)
        if self._baseline_score == 0:
            return False
        if current_score > self._baseline_score * threshold_factor:
            return True
        return False