import joblib
import numpy as np
import pandas as pd


class FraudPredictor:

    def __init__(self):

        self.model = joblib.load("models/fraud_model.pkl")

        self.scaler = joblib.load("models/scaler.pkl")

        print("Model Loaded Successfully.")

    def preprocess(self, transaction):

        df = pd.DataFrame([transaction])

        df[["Time", "Amount"]] = self.scaler.transform(
            df[["Time", "Amount"]]
        )

        return df

    def predict(self, transaction):

        processed = self.preprocess(transaction)

        probability = self.model.predict_proba(processed)[0][1]

        prediction = self.model.predict(processed)[0]

        return {
            "prediction": "Fraud" if prediction == 1 else "Legitimate",
            "fraud_probability": round(float(probability), 4)
        }


if __name__ == "__main__":

    sample_transaction = {
        "Time": 1000,
        "V1": -1.359807,
        "V2": -0.072781,
        "V3": 2.536346,
        "V4": 1.378155,
        "V5": -0.338321,
        "V6": 0.462388,
        "V7": 0.239599,
        "V8": 0.098698,
        "V9": 0.363787,
        "V10": 0.090794,
        "V11": -0.551600,
        "V12": -0.617801,
        "V13": -0.991390,
        "V14": -0.311169,
        "V15": 1.468177,
        "V16": -0.470401,
        "V17": 0.207971,
        "V18": 0.025791,
        "V19": 0.403993,
        "V20": 0.251412,
        "V21": -0.018307,
        "V22": 0.277838,
        "V23": -0.110474,
        "V24": 0.066928,
        "V25": 0.128539,
        "V26": -0.189115,
        "V27": 0.133558,
        "V28": -0.021053,
        "Amount": 149.62
    }

    predictor = FraudPredictor()

    result = predictor.predict(sample_transaction)

    print("\nPrediction Result")
    print("=" * 40)
    print(result)