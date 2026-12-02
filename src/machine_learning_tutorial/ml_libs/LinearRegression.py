
import numpy as np


def predict_single(features, coefficients, intercept):
    """
    Make a prediction using linear regression.

    Parameters:
    - features: array of feature values
    - coefficients: array of model coefficients
    - intercept: model intercept

    Returns:
    - prediction: single predicted value
    """
    features = np.array(features)
    coefficients = np.array(coefficients)
    return features @ coefficients + intercept

class SimpleLinearRegression:
    """A simple linear regression model with additional features."""

    def __init__(self, coefficients=None, intercept=0.0):
        self.coef_ = np.array(coefficients) if coefficients is not None else None
        self.intercept_ = intercept
        self.n_features_ = len(self.coef_) if self.coef_ is not None else None

    def __repr__(self):
        return f"{type(self).__name__}(coef={self.coef_}, intercept={self.intercept_})"

    def predict(self, X):
        """Make predictions for input data."""
        X = np.array(X)

        if self.coef_ is None:
            raise ValueError("Model has not been fitted yet!")

        if X.shape[1] != len(self.coef_):
            raise ValueError(
                f"Feature count mismatch: input has {X.shape[1]} features, "
                f"model expects {len(self.coef_)}"
            )

        return X @ self.coef_ + self.intercept_

    def get_params(self):
        """Get model parameters."""
        return {
            'coefficients': self.coef_,
            'intercept': self.intercept_,
            'n_features': self.n_features_
        }

    def score_sample(self, x):
        """
        Score a single sample (show contribution of each feature).

        Parameters:
        - x: 1D array of features

        Returns:
        - dict with feature contributions
        """
        x = np.array(x)
        if x.ndim != 1:
            raise ValueError("Expected 1D array for single sample")

        if len(x) != len(self.coef_):
            raise ValueError(f"Expected {len(self.coef_)} features, got {len(x)}")

        contributions = x * self.coef_

        return {
            'features': x,
            'coefficients': self.coef_,
            'contributions': contributions,
            'intercept': self.intercept_,
            'total': contributions.sum() + self.intercept_,
            'n_features': self.n_features_
        }