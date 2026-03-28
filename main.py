import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from catboost import CatBoostClassifier # type: ignore

# Load dataset
df = pd.read_csv("data.csv")
print("Dataset Preview:")
print(df.head())

# Features and Target
X = df[['StudyHours', 'Attendance', 'PreviousScore', 'Assignments', 'Projects']]
y = df['Pass']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create CatBoost model
model = CatBoostClassifier(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    verbose=0
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature Importance
importances = model.get_feature_importance()
features = X.columns

plt.bar(features, importances)
plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance - CatBoost")
plt.show()

# Predict new student
new_student = [[6, 85, 70, 75, 80]]
prediction = model.predict(new_student)

if prediction[0] == 1:
    print("\nThe student is predicted to PASS.")
else:
    print("\nThe student is predicted to FAIL.")