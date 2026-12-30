
import pickle
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

# Define the custom transformer used during training
class OutlierHandler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)

        IQR = Q3 - Q1

        self.lower_limit = Q1 - 1.5 * IQR
        self.upper_limit = Q3 + 1.5 * IQR

        return self

    def transform(self, X):
        X = np.clip(
            X,
            self.lower_limit,
            self.upper_limit
        )
        return X


# Load saved model
print("NumPy Version:", np.__version__)

try:
    with open("best_coating_durability_model.pkl", "rb") as file:
        model = pickle.load(file)

    print("Model loaded successfully!")

except Exception as e:
    print("Model Loading Error:", e)
