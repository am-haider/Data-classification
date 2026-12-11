# PROJECT 2: DATA CLASSIFICATION USING AI
"""Classify iris flowers into species with k-nearest neighbours (KNN)."""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def train_model(n_neighbors=5, test_size=0.2, random_state=42):
    """Train a KNN classifier on the Iris dataset.

    Returns (model, scaler, iris, X_test, y_test), where X_test is already
    scaled with the returned scaler.
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)

    return model, scaler, iris, X_test, y_test


def predict_species(model, scaler, iris, measurements):
    """Predict the species name for one flower's four measurements (cm)."""
    flower = scaler.transform(np.array([measurements], dtype=float))
    return iris.target_names[model.predict(flower)[0]]


def main():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["Species"] = iris.target
    print("First Five Rows:\n")
    print(df.head())

    model, scaler, iris, X_test, y_test = train_model()
    print("\nTraining Samples:", len(iris.data) - len(X_test))
    print("Testing Samples :", len(X_test))

    y_pred = model.predict(X_test)
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    print("\nPredicted Class:", predict_species(model, scaler, iris, [5.1, 3.5, 1.4, 0.2]))


if __name__ == "__main__":
    main()
