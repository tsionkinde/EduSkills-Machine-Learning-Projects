import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
X,y_true=make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.5,
    random_state=42
)
plt.scatter(X[:,0],X[:,1])
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Customer Data")
plt.show()
from sklearn.mixture import GaussianMixture
gmm=GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)
gmm.fit(X)
labels=gmm.predict(X)
print(labels)
plt.scatter(
    X[:,0],
    X[:,1],
    c=labels

)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("GMM Customer Clusters")
plt.show()
probabilities=gmm.predict_proba(X)
print(probabilities[:5])

