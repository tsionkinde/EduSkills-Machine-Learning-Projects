from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report
data=load_breast_cancer()
X=data.data
y=data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
model=SVC(kernel="rbf",C=1.0,gamma="scale")
model.fit(X_train,y_train)
predctions=model.predict(X_test)
print("Accuracy",accuracy_score(y_test,predctions))
print(classification_report(y_test,predctions))