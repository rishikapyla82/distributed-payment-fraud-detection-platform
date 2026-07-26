import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class FraudPreprocessor:

    def __init__(self, data_path):
        self.data_path = data_path
        self.scaler = StandardScaler()

    def load_data(self):
        """Load the fraud dataset."""

        print("Loading dataset...")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Dataset not found at: {self.data_path}"
            )

        df = pd.read_csv(self.data_path)

        print(f"Dataset Loaded Successfully!")
        print(f"Dataset Shape: {df.shape}")

        return df

    def preprocess(self, df):
        """Preprocess the dataset."""

        print("Preprocessing dataset...")

        # Separate features and target
        X = df.drop("Class", axis=1)
        y = df["Class"]

        # Scale Time and Amount columns
        X[["Time", "Amount"]] = self.scaler.fit_transform(
            X[["Time", "Amount"]]
        )

        print("Scaling completed.")

        return X, y

    def split_data(self, X, y):
        """Split dataset into training and testing sets."""

        print("Splitting dataset...")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        return X_train, X_test, y_train, y_test

    def save_scaler(self):
        """Save the trained scaler."""

        os.makedirs("models", exist_ok=True)

        scaler_path = os.path.join("models", "scaler.pkl")

        joblib.dump(self.scaler, scaler_path)

        print(f"Scaler saved at {scaler_path}")


if __name__ == "__main__":

    # Run this file from the PROJECT ROOT:
    # python fraud-service/ml/preprocessing.py

    DATASET_PATH = "dataset/creditcard.csv"

    preprocessor = FraudPreprocessor(DATASET_PATH)

    df = preprocessor.load_data()

    X, y = preprocessor.preprocess(df)

    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)

    preprocessor.save_scaler()

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")