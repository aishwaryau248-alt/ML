import numpy as np
from app.logger import logger

class Predictor:
    def __init__(self, model):
        self.model = model

    def predict(self, data):
        logger.info("Prediction request: %s", data.dict())
        features = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        species = ["setosa", "versicolor", "virginica"]
        result = {
            "species": species[prediction],
            "confidence": float(f"{max(probabilities):.2f}")
        }
        logger.info("Prediction response: %s", result)
        return result