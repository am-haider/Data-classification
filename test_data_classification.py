"""Tests for Data_classification.py. Run with: python -m unittest"""

import unittest

from sklearn.metrics import accuracy_score

from Data_classification import predict_species, train_model


class TestDataClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.scaler, cls.iris, cls.X_test, cls.y_test = train_model()

    def test_test_set_size(self):
        # 20% of the 150 iris flowers.
        self.assertEqual(len(self.y_test), 30)

    def test_accuracy_is_high(self):
        accuracy = accuracy_score(self.y_test, self.model.predict(self.X_test))
        self.assertGreaterEqual(accuracy, 0.9)

    def test_predicts_setosa_example(self):
        species = predict_species(
            self.model, self.scaler, self.iris, [5.1, 3.5, 1.4, 0.2]
        )
        self.assertEqual(species, "setosa")

    def test_predicts_virginica_example(self):
        species = predict_species(
            self.model, self.scaler, self.iris, [6.3, 3.3, 6.0, 2.5]
        )
        self.assertEqual(species, "virginica")


if __name__ == "__main__":
    unittest.main()
