import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

df = pd.read_csv(DATA_PATH)


#drop useless columns (Customer_ID, Name, Email) all at once
df = df.drop(columns=["Last_Support_Ticket", "Customer_ID", "Name", "Email"])

#splitting X and Y
X = df.drop(columns=["Churn"])
y = df.Churn

#train test split (stratify keeps Churn % balanced in both splits)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


#separate categorical and numerical features
cat_feat = ["Login_Frequency"]
num_feat = ["Account_Age_Days", "Daily_Usage_Mins"]


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_feat),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_feat),   #drop to reduce one dimension
    ]
)


#helper to print full metrics (not just accuracy)
def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"=== {name} ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}\n")



from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Redefine and fit the winning tuned Elastic-Net LogisticRegression pipeline
final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                solver="saga",
                alpha=0.01,
                l1_ratio=0.5,
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)

final_pipeline.fit(X_train, y_train)

model_path = Path("../models/model.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_pipeline, model_path)
print(f"Saved tuned model pipeline to {model_path}")