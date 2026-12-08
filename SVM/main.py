import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load the dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# 2. Explore its features
print("--- Dataset Shape ---")
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}\n")

print("--- First 5 Rows of Features ---")
print(X.head(), "\n")

print("--- Summary Statistics (First 5 Features) ---")
print(X.iloc[:, :5].describe(), "\n")

# 3. Check class distribution
print("--- Class Distribution ---")
class_counts = y.value_counts()
for idx, count in class_counts.items():
  label_name = data.target_names[idx]
  percentage = (count / len(y)) * 100
  print(f"Class {idx} ({label_name}): {count} samples ({percentage:.2f}%)")
print()

# 4. Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train a Linear SVM
linear_svm = SVC(kernel="linear", C=1.0, random_state=42)
linear_svm.fit(X_train_scaled, y_train)
linear_preds = linear_svm.predict(X_test_scaled)

# 7. Train an RBF SVM
rbf_svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
rbf_svm.fit(X_train_scaled, y_train)
rbf_preds = rbf_svm.predict(X_test_scaled)

# 8. Compare their performance
print("--- Model Comparison (Default Hyperparameters) ---")
print(f"Linear SVM Accuracy: {accuracy_score(y_test, linear_preds):.4f}")
print(f"RBF SVM Accuracy:    {accuracy_score(y_test, rbf_preds):.4f}\n")

# 9. Experiment with different C and gamma values (using GridSearchCV on RBF)
print("--- Hyperparameter Tuning (C and gamma) ---")
param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "kernel": ["rbf"],
}

grid_search = GridSearchCV(SVC(random_state=42), param_grid, cv=5, scoring="f1")
grid_search.fit(X_train_scaled, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation F1-Score: {grid_search.best_score_:.4f}\n")

# 10. Evaluate precision, recall, F1-score, and confusion matrix for the best model
best_model = grid_search.best_estimator_
best_preds = best_model.predict(X_test_scaled)

print("--- Final Evaluation (Tuned RBF SVM) ---")
print(f"Test Accuracy: {accuracy_score(y_test, best_preds):.4f}\n")

print("Classification Report:")
print(
    classification_report(
        y_test, best_preds, target_names=data.target_names
    )
)

print("Confusion Matrix:")
cm = confusion_matrix(y_test, best_preds)
cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {name}" for name in data.target_names],
    columns=[f"Predicted {name}" for name in data.target_names],
)
print(cm_df)
