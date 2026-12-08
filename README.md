# Data Classification — Iris Flowers

Classify iris flowers into their species with k-nearest neighbours (KNN).
A beginner-friendly classification project using scikit-learn's built-in
Iris dataset.

## Dataset

The classic Iris dataset (150 flowers, loaded with
`sklearn.datasets.load_iris` — no file download needed):

- 4 features: sepal length, sepal width, petal length, petal width (cm)
- 3 species: setosa, versicolor, virginica (50 flowers each)

## Approach

`Data_classification.py`, step by step:

1. **Load** the Iris dataset into a pandas DataFrame.
2. **Split** 80% train / 20% test, stratified so each species is equally
   represented (`random_state=42`).
3. **Scale** the features with `StandardScaler` (KNN measures distances,
   so features need a common scale).
4. **Train** a `KNeighborsClassifier` with `k=5`.
5. **Evaluate** — prints accuracy, the confusion matrix and a full
   classification report (precision, recall, F1 per species).
6. **Predict** a new flower: `[5.1, 3.5, 1.4, 0.2]` (a setosa) is scaled
   with the same scaler and classified.

## How to run

```bash
pip install -r requirements.txt
python Data_classification.py
```

The script prints the first five rows, the train/test sizes, the accuracy,
confusion matrix, classification report and the predicted species for the
new flower.
