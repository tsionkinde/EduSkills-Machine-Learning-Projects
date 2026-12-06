import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import  mean_absolute_error,mean_squared_log_error,r2_score,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
df=pd.read_csv("student_exam_performance.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
num_features=[
    "previous_exam_score",
    "attendance_percentage",
    "assignment_completion_rate",
    "study_hours_per_day",
    "practice_tests_completed",
    "exam_preparation_days",
    "sleep_hours",
    "stress_level",
    "exam_anxiety_level",
    "time_management_score",
]
cat_features = [
    "study_consistency",
    "study_environment",
    "revision_frequency",
    "motivation_level",
    "exam_difficulty",
]
target = "exam_score"

X = df[num_features + cat_features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
])
preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features),
])
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression()),
])
model.fit(X_train, y_train)
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
print(f"Train R^2: {r2_score(y_train, y_train_pred):.4f}")
print(f"Test R^2:  {r2_score(y_test, y_test_pred):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")
print(f"Test MAE:  {mean_absolute_error(y_test, y_test_pred):.4f}")
ohe_names = (
    model.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(cat_features)
)
feature_names = num_features + list(ohe_names)
coefs = model.named_steps["regressor"].coef_

coef_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefs,
}).sort_values(by="coefficient", key=abs, ascending=False)

print("\nTop features by magnitude:")
print(coef_table.head(12).to_string(index=False))