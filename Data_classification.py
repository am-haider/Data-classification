
# PROJECT 2: DATA CLASSIFICATION USING AI

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)

# Step 1: Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create DataFrame (Optional)
df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

print("First Five Rows:\n")
print(df.head())

# Step 2: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# Step 3: Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Train KNN Model

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)

# Step 5: Prediction
y_pred = model.predict(X_test)

# Step 6: Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test,y_pred,target_names=iris.target_names))

# Step 7: Predict New Flower

new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])

new_flower = scaler.transform(new_flower)

prediction = model.predict(new_flower)

print("\nPredicted Class:", iris.target_names[prediction[0]])