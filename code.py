# 🌲 Forest Cover Type Prediction System
"""
Objective:
Predict the type of forest cover (1–7) using data from Roosevelt National Forest.

Cover Types:
1 - Spruce/Fir
2 - Lodgepole Pine
3 - Ponderosa Pine
4 - Cottonwood/Willow
5 - Aspen
6 - Douglas-fir
7 - Krummholz
"""

# =========================
# 1. Import Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# =========================
# 2. Helper Functions
# =========================

def clean_data(df):
    """Handle missing and infinite values."""
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df


def feature_engineering(df):
    """Add engineered features as per dataset analysis."""
    if all(col in df.columns for col in ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]):
        df["Hillshade_Mean"] = df[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].mean(axis=1)

    if all(col in df.columns for col in ["Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"]):
        df["Dist_to_Hydrology"] = np.sqrt(
            df["Horizontal_Distance_To_Hydrology"] ** 2 + df["Vertical_Distance_To_Hydrology"] ** 2
        )

    if "Aspect" in df.columns:
        df["Aspect_sin"] = np.sin(np.deg2rad(df["Aspect"]))
        df["Aspect_cos"] = np.cos(np.deg2rad(df["Aspect"]))

    return df


def train_model(train_path, model_path="forest_cover_model.joblib"):
    """Train model and save it."""
    print(f"📂 Loading training data from: {train_path}")
    df = pd.read_csv(train_path)
    print(f"✅ Loaded dataset with shape {df.shape}")

    # Clean + Feature Engineering
    df = clean_data(df)
    df = feature_engineering(df)

    # Split features & target
    X = df.drop(columns=["Cover_Type"])
    y = df["Cover_Type"]

    # Encode any non-numeric columns
    for c in X.select_dtypes(include="object").columns:
        X[c] = pd.factorize(X[c])[0]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Pipeline
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    # Hyperparameter tuning
    param_dist = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 10, 20, 30],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4]
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipe, param_distributions=param_dist, n_iter=10,
        cv=cv, scoring="accuracy", verbose=2, n_jobs=-1, random_state=42
    )

    print("🔁 Training model...")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Evaluation
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Model Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    plt.figure(figsize=(8,6))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # Save model
    joblib.dump(best_model, model_path)
    print(f"💾 Model saved as '{model_path}'")

    return best_model, X.columns


def predict_data(model_path, feature_columns, test_path=None):
    """Predict forest cover type for new data or user input."""
    model = joblib.load(model_path)

    if test_path and os.path.exists(test_path):
        print(f"\n📂 Loading test data from: {test_path}")
        test_df = pd.read_csv(test_path)
        test_df = clean_data(test_df)
        test_df = feature_engineering(test_df)

        # Align columns
        for col in feature_columns:
            if col not in test_df.columns:
                test_df[col] = 0
        test_df = test_df[feature_columns]

        preds = model.predict(test_df)
        print("✅ Predictions complete!")
        result = pd.DataFrame({"Id": range(1, len(preds)+1), "Predicted_Cover_Type": preds})
        result.to_csv("forest_cover_predictions.csv", index=False)
        print("📁 Saved predictions as 'forest_cover_predictions.csv'")
        return result

    else:
        print("⚠ No test data found. Enter manual input:")
        sample = {}
        for col in feature_columns:
            sample[col] = float(input(f"Enter {col}: "))
        sample_df = pd.DataFrame([sample])
        pred = model.predict(sample_df)[0]
        print(f"\n🌳 Predicted Forest Cover Type: {pred}")
        return pred


# =========================
# 3. Main Execution
# =========================
if __name__ == "__main__":
    TRAIN_PATH = (r"C:\Users\smdma\OneDrive\Desktop\kcd project\Forest_Prediction\train.csv")  # ✅ uploaded dataset
    TEST_PATH = r"/mnt/data/test.csv"        # Optional
    MODEL_PATH = "forest_cover_model.joblib"

    if not os.path.exists(MODEL_PATH):
        print("🚀 No existing model found. Training new model...")
        model, cols = train_model(TRAIN_PATH, MODEL_PATH)
    else:
        print("✅ Using existing model.")
        model = joblib.load(MODEL_PATH)
        df_temp = pd.read_csv(TRAIN_PATH, nrows=1)
        df_temp = feature_engineering(df_temp)
        cols = [c for c in df_temp.columns if c != "Cover_Type"]

    predict_data(MODEL_PATH, cols, TEST_PATH)