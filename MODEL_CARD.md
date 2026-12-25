# Model Card — Iris Data Classification

## Model

`KNeighborsClassifier` with `k=5` from scikit-learn, in
`Data_classification.py`. Features are scaled with `StandardScaler`
before training, because KNN measures distances and the four
measurements need a common scale.

## Data

The classic Iris dataset built into scikit-learn
(`sklearn.datasets.load_iris`, no download needed): 150 flowers,
50 each of setosa, versicolor and virginica, with four features in
centimetres — sepal length, sepal width, petal length, petal width.

## Evaluation

- Stratified 80% train / 20% test split (`random_state=42`), so each
  species is equally represented and the test set has 30 flowers.
- The script prints accuracy, the confusion matrix and a full
  classification report (precision, recall, F1 per species).
- The unit tests in `test_data_classification.py` check that the test
  set has 30 flowers, that test accuracy is at least 0.9, and that two
  known examples are classified correctly:
  `[5.1, 3.5, 1.4, 0.2]` → setosa and `[6.3, 3.3, 6.0, 2.5]` → virginica.

## Limitations

- Iris is a small, clean, well-separated teaching dataset. High accuracy
  here does not show how the approach would do on noisy, real-world
  measurements.
- KNN stores the training data and classifies by distance, so results
  depend on the scaling and on the choice of `k`; neither was tuned
  beyond the defaults used here.
- The model only knows the three Iris species and the four measurements
  above; it cannot classify other flowers or handle missing values.

## How to run

```bash
pip install -r requirements.txt
python Data_classification.py
python -m unittest
```
