
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "college_student_placement_dataset.csv"
MODEL_DIR = BASE_DIR / "model"

df = pd.read_csv(DATASET_PATH)

# Remove duplicate rows
df = df.drop_duplicates()

# Input and output
X = df.drop(columns=["Placement", "College_ID"])
y = df["Placement"].str.strip().str.title()

# Features
numeric_features = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed"
]

categorical_features = ["Internship_Experience"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42
    ))
])

# Train
print("Training model...")
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Replace an accidentally created model file with the required directory
if MODEL_DIR.is_file():
    MODEL_DIR.unlink()
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save model
joblib.dump(model, MODEL_DIR / "placement_model.pkl")

# Save accuracy
joblib.dump(accuracy, MODEL_DIR / "accuracy.pkl")

print("\nModel saved successfully!")

 