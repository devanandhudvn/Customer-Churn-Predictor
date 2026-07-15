"""
Customer Churn Predictor
========================
End-to-end ML pipeline for predicting customer churn.

Fixes applied:
- NaN issue from pd.cut() resolved
- Final NaN safety fill
- Stable Logistic Regression training
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    f1_score
)

from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class CustomerChurnPredictor:

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.best_model = None
        self.feature_names = None

    # -------------------------------
    # Synthetic Data Generator
    # -------------------------------
    def generate_synthetic_data(self, n_samples=5000):
        np.random.seed(self.random_state)

        df = pd.DataFrame({
            "customer_id": range(1, n_samples + 1),
            "tenure": np.random.randint(1, 73, n_samples),
            "monthly_charges": np.random.uniform(20, 120, n_samples),
            "total_charges": np.random.uniform(100, 8000, n_samples),
            "contract_type": np.random.choice(
                ["Month-to-month", "One year", "Two year"], n_samples, p=[0.5, 0.3, 0.2]
            ),
            "payment_method": np.random.choice(
                ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples
            ),
            "internet_service": np.random.choice(
                ["DSL", "Fiber optic", "No"], n_samples, p=[0.4, 0.4, 0.2]
            ),
            "online_security": np.random.choice(["Yes", "No", "No internet service"], n_samples),
            "tech_support": np.random.choice(["Yes", "No", "No internet service"], n_samples),
            "num_services": np.random.randint(0, 8, n_samples),
            "support_tickets": np.random.poisson(2, n_samples),
            "payment_failures": np.random.binomial(3, 0.1, n_samples),
        })

        churn_prob = (
            0.05
            + (df["tenure"] < 12) * 0.30
            + (df["contract_type"] == "Month-to-month") * 0.25
            + (df["support_tickets"] > 3) * 0.20
            + (df["payment_failures"] > 0) * 0.15
            + (df["monthly_charges"] > 80) * 0.10
            + (df["num_services"] < 2) * 0.15
        )

        churn_prob = np.clip(churn_prob, 0, 1)
        df["churn"] = (np.random.rand(n_samples) < churn_prob).astype(int)

        return df

    # -------------------------------
    # Load Data
    # -------------------------------
    def load_data(self, filepath=None):
        if filepath:
            df = pd.read_csv(filepath)
        else:
            df = self.generate_synthetic_data()
        return df

    # -------------------------------
    # Preprocessing
    # -------------------------------
    def preprocess_data(self, df):
        df = df.copy()

        if "customer_id" in df.columns:
            df.drop(columns=["customer_id"], inplace=True)

        # Encode categorical variables
        cat_cols = df.select_dtypes(include="object").columns
        for col in cat_cols:
            if col != "churn":
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le

        # Feature engineering
        df["avg_monthly_spend"] = df["total_charges"] / (df["tenure"] + 1)

        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[0, 12, 24, 48, 72],
            labels=[0, 1, 2, 3],
            include_lowest=True
        ).astype(int)

        # FINAL NaN SAFETY NET
        df.fillna(0, inplace=True)

        return df

    # -------------------------------
    # Feature / Target Split
    # -------------------------------
    def prepare_features(self, df):
        X = df.drop("churn", axis=1)
        y = df["churn"]
        self.feature_names = X.columns.tolist()
        return X, y

    # -------------------------------
    # Handle Imbalance
    # -------------------------------
    def handle_imbalance(self, X, y):
        print("\nOriginal class distribution:")
        print(y.value_counts())

        smote = SMOTE(random_state=self.random_state)
        X_res, y_res = smote.fit_resample(X, y)

        print("\nAfter SMOTE:")
        print(pd.Series(y_res).value_counts())

        return X_res, y_res

    # -------------------------------
    # Train Models
    # -------------------------------
    def train_models(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=10, random_state=self.random_state, n_jobs=-1
            )
        }

        if XGBOOST_AVAILABLE:
            models["XGBoost"] = XGBClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=6,
                random_state=self.random_state,
                eval_metric="logloss"
            )

        print("\nMODEL TRAINING & CROSS-VALIDATION")
        print("=" * 60)

        scores = {}

        for name, model in models.items():
            X_use = X_scaled if name == "Logistic Regression" else X_train
            model.fit(X_use, y_train)
            cv = cross_val_score(model, X_use, y_train, cv=5, scoring="roc_auc")
            scores[name] = cv.mean()

            print(f"{name}: ROC-AUC = {cv.mean():.4f}")

            self.models[name] = model

        best_name = max(scores, key=scores.get)
        self.best_model = self.models[best_name]

        print("\nBEST MODEL:", best_name)

    # -------------------------------
    # Evaluation
    # -------------------------------
    def evaluate_model(self, X_test, y_test):
        model_name = [k for k, v in self.models.items() if v == self.best_model][0]
        X_use = self.scaler.transform(X_test) if model_name == "Logistic Regression" else X_test

        y_pred = self.best_model.predict(X_use)
        y_prob = self.best_model.predict_proba(X_use)[:, 1]

        print("\nEVALUATION:", model_name)
        print(classification_report(y_test, y_pred))
        print("ROC-AUC:", roc_auc_score(y_test, y_prob))
        print("F1:", f1_score(y_test, y_pred))

        return y_pred, y_prob

    # -------------------------------
    # Visualization
    # -------------------------------
    def plot_results(self, X_test, y_test):
        model_name = [k for k, v in self.models.items() if v == self.best_model][0]
        X_use = self.scaler.transform(X_test) if model_name == "Logistic Regression" else X_test

        y_prob = self.best_model.predict_proba(X_use)[:, 1]
        y_pred = self.best_model.predict(X_use)

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", ax=axes[0, 0])
        axes[0, 0].set_title("Confusion Matrix")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[0, 1].plot(fpr, tpr)
        axes[0, 1].set_title("ROC Curve")

        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        axes[1, 0].plot(recall, precision)
        axes[1, 0].set_title("Precision-Recall Curve")

        if hasattr(self.best_model, "feature_importances_"):
            imp = self.best_model.feature_importances_
            idx = np.argsort(imp)[-10:]
            axes[1, 1].barh(range(len(idx)), imp[idx])
            axes[1, 1].set_yticks(range(len(idx)))
            axes[1, 1].set_yticklabels([self.feature_names[i] for i in idx])
            axes[1, 1].set_title("Top Features")

        plt.tight_layout()
        plt.show()

    # -------------------------------
    # Prediction
    # -------------------------------
    def predict_churn_probability(self, customer):
        df = pd.DataFrame([customer])

        for col, le in self.label_encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        df["avg_monthly_spend"] = df["total_charges"] / (df["tenure"] + 1)
        df["tenure_group"] = pd.cut(
            df["tenure"], bins=[0, 12, 24, 48, 72], labels=[0, 1, 2, 3], include_lowest=True
        ).astype(int)

        df = df.reindex(columns=self.feature_names, fill_value=0)

        model_name = [k for k, v in self.models.items() if v == self.best_model][0]
        if model_name == "Logistic Regression":
            df = self.scaler.transform(df)

        prob = self.best_model.predict_proba(df)[0][1]

        return {
            "churn_probability": prob,
            "risk": "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
        }


# -------------------------------
# MAIN
# -------------------------------
def main():
    predictor = CustomerChurnPredictor()

    df = predictor.load_data()
    df = predictor.preprocess_data(df)

    X, y = predictor.prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train, y_train = predictor.handle_imbalance(X_train, y_train)

    predictor.train_models(X_train, y_train)
    predictor.evaluate_model(X_test, y_test)
    predictor.plot_results(X_test, y_test)

    sample_customer = {
        "tenure": 3,
        "monthly_charges": 85.5,
        "total_charges": 256.5,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "tech_support": "No",
        "num_services": 2,
        "support_tickets": 4,
        "payment_failures": 1
    }

    print("\nSample Prediction:")
    print(predictor.predict_churn_probability(sample_customer))


if __name__ == "__main__":
    main()
