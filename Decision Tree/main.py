import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
data = {
    "study_hours": [
        1,2,3,4,5,6,7,2,3,5,
        1,4,6,7,8,2,3,5,6,4,
        1,2,4,5,7,8,3,6,2,5,
        4,5,6,7,8,1,2,3,4,6,
        7,8,5,3,2,1,4,6,7,5,
        2,3,5,6,7,8,4,1,3,6,
        5,7,8,2,4,6,3,5,1,7,
        8,6,4,3,5,2,7,1,6,8,
        3,4,5,7,2,6,8,1,4,5,
        6,7,3,2,8,5,4,1,7,6
    ],

    "attendance": [
        40,50,60,75,85,90,95,45,65,80,
        30,70,88,92,98,55,60,85,90,75,
        35,50,72,80,95,96,65,89,48,82,
        70,85,90,95,98,25,45,55,75,88,
        92,97,83,62,50,30,72,91,96,85,
        48,65,82,90,94,98,75,35,60,89,
        84,95,99,50,72,90,62,80,28,96,
        98,91,70,65,85,45,94,32,88,99,
        60,75,85,95,50,90,98,30,72,83,
        89,95,65,48,99,85,70,25,94,91
    ],

    "assignment_completion": [
        30,40,55,70,85,95,98,35,60,80,
        20,65,90,95,100,45,50,85,92,75,
        25,40,70,82,98,100,55,90,38,85,
        65,80,92,98,100,15,35,50,72,90,
        95,100,85,58,42,20,75,95,98,88,
        40,60,85,95,98,100,72,25,55,92,
        87,96,100,45,70,93,60,82,18,98,
        100,95,68,62,90,38,98,22,92,100,
        55,72,88,98,45,95,100,20,75,85,
        90,98,60,40,100,88,72,15,96,94
    ],

    "practice_tests": [
        1,2,3,4,5,7,8,1,3,5,
        0,4,6,8,10,2,3,6,7,5,
        0,1,4,5,8,9,3,7,2,6,
        4,5,7,8,10,0,1,2,4,7,
        9,10,6,3,2,0,5,8,9,7,
        1,3,6,8,9,10,5,0,2,7,
        6,9,10,2,4,8,3,6,0,9,
        10,8,5,3,7,1,9,0,8,10,
        2,4,6,9,1,8,10,0,5,6,
        7,9,3,2,10,6,5,0,9,8
    ],

    "passed": [
        0,0,0,1,1,1,1,0,0,1,
        0,0,1,1,1,0,0,1,1,1,
        0,0,1,1,1,1,0,1,0,1,
        0,1,1,1,1,0,0,0,1,1,
        1,1,1,0,0,0,1,1,1,1,
        0,0,1,1,1,1,1,0,0,1,
        1,1,1,0,1,1,0,1,0,1,
        1,1,0,0,1,0,1,0,1,1,
        0,1,1,1,0,1,1,0,1,1,
        1,1,0,0,1,1,1,0,1,1
    ]
}
df=pd.DataFrame(data)
print(df)
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Statistics:")
print(df.describe())

# Check for duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())
X=df[["study_hours","attendance"]]
y=df["passed"]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)
model=DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
accuracy=accuracy_score(y_test,predictions)
precision=precision_score(
    y_test,predictions,zero_division=0
)
recall=recall_score(
    y_test,predictions,zero_division=0
)
f1=f1_score(
    y_test,predictions,zero_division=0
)
print("\nModel Evaluation:")
print("Predictions:", predictions)
print("Actual:", y_test.values)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Fail", "Pass"],
    zero_division=0
))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
new_student = pd.DataFrame({
    "study_hours": [4],
    "attendance": [80]
})
new_prediction = model.predict(new_student)
if new_prediction[0] == 1:
    print("\nNew Student Prediction: PASS")
else:
    print("\nNew Student Prediction: FAIL")
# Get prediction probabilities
probabilities = model.predict_proba(new_student)
print("Probability of failing:", probabilities[0][0])
print("Probability of passing:", probabilities[0][1])
plt.figure(figsize=(12, 7))

plot_tree(
    model,
    feature_names=["study_hours", "attendance"],
    class_names=["Fail", "Pass"],
    filled=True
)

plt.show()
