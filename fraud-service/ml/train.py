import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.preprocessing import StandardScaler


class FraudTrainer:

    def __init__(self):

        self.scaler = StandardScaler()

        self.model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss"
        )

    def load_dataset(self):

        print("Loading Dataset...")

        df = pd.read_csv("dataset/creditcard.csv")

        return df

    def preprocess(self, df):

        X = df.drop("Class", axis=1)
        y = df["Class"]

        X[["Time", "Amount"]] = self.scaler.fit_transform(
            X[["Time", "Amount"]]
        )

        return train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=42
        )

    def train(self, X_train, y_train):

        print("Training Model...")

        self.model.fit(X_train, y_train)

        print("Training Completed.")

    def evaluate(self, X_test, y_test):

        predictions = self.model.predict(X_test)

        probabilities = self.model.predict_proba(X_test)[:,1]

        accuracy = accuracy_score(y_test,predictions)
        precision = precision_score(y_test,predictions)
        recall = recall_score(y_test,predictions)
        f1 = f1_score(y_test,predictions)
        auc = roc_auc_score(y_test,probabilities)

        print("\nModel Performance")
        print("="*40)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {auc:.4f}")

        print("\nClassification Report\n")

        print(classification_report(y_test,predictions))

        cm = confusion_matrix(y_test,predictions)

        plt.imshow(cm)

        plt.title("Confusion Matrix")

        plt.colorbar()

        plt.savefig("models/confusion_matrix.png")

        plt.close()

    def save_model(self):

        os.makedirs("models",exist_ok=True)

        joblib.dump(
            self.model,
            "models/fraud_model.pkl"
        )

        print("Model Saved Successfully")


if __name__=="__main__":

    trainer=FraudTrainer()

    df=trainer.load_dataset()

    X_train,X_test,y_train,y_test=trainer.preprocess(df)

    trainer.train(X_train,y_train)

    trainer.evaluate(X_test,y_test)

    trainer.save_model()