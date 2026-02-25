"""Module de calibration du suivi oculaire."""
import numpy as np
from  sklearn.linear_model import Ridge 
from sklearn.preprocessing import PolynomialFeatures

class Calibrator:
    def __init__(self):
        self.calibration_data = []
        self.model = Ridge(alpha = 0.01)
        self.is_calibrated = False
        self.poly = PolynomialFeatures(degree=2)

    def add_calibration_data(self, iris_position, reading_position):
        self.calibration_data.append((iris_position, reading_position))

    def train_model(self):  
        x = [self.calibration_data[i][0] for i in range(len(self.calibration_data))]
        y = [self.calibration_data[i][1] for i in range(len(self.calibration_data))]
        x_poly = self.poly.fit_transform(x)
        self.model.fit(x_poly, y)
        self.is_calibrated = True

    def predict(self , iris_position):
        x_poly = self.poly.transform([iris_position])
        return self.model.predict(x_poly)

    def is_ready(self):
        return len(self.calibration_data) >= 9
