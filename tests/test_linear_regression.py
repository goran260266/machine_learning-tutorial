import numpy as np
import pytest

from machine_learning_tutorial.ml_libs.LinearRegression import (
    SimpleLinearRegression,
    predict_single,
)


def test_predict_single_calculates_linear_prediction() -> None:
    prediction = predict_single([2, 3], [4, -1], intercept=5)

    assert prediction == 10


def test_predict_returns_predictions_for_multiple_samples() -> None:
    model = SimpleLinearRegression(coefficients=[2, -1], intercept=3)

    predictions = model.predict([[1, 2], [3, 4]])

    np.testing.assert_array_equal(predictions, [3, 5])


def test_predict_rejects_unfitted_model() -> None:
    model = SimpleLinearRegression()

    with pytest.raises(ValueError, match="not been fitted"):
        model.predict([[1, 2]])


def test_predict_rejects_wrong_number_of_features() -> None:
    model = SimpleLinearRegression(coefficients=[1, 2])

    with pytest.raises(ValueError, match="Feature count mismatch"):
        model.predict([[1, 2, 3]])


def test_get_params_returns_coefficients_intercept_and_feature_count() -> None:
    model = SimpleLinearRegression(coefficients=[1.5, -2], intercept=0.5)

    params = model.get_params()

    np.testing.assert_array_equal(params["coefficients"], [1.5, -2])
    assert params["intercept"] == 0.5
    assert params["n_features"] == 2


def test_score_sample_reports_contributions_and_total() -> None:
    model = SimpleLinearRegression(coefficients=[2, -3], intercept=4)

    result = model.score_sample([5, 2])

    np.testing.assert_array_equal(result["features"], [5, 2])
    np.testing.assert_array_equal(result["coefficients"], [2, -3])
    np.testing.assert_array_equal(result["contributions"], [10, -6])
    assert result["intercept"] == 4
    assert result["total"] == 8
    assert result["n_features"] == 2


def test_score_sample_rejects_non_1d_input() -> None:
    model = SimpleLinearRegression(coefficients=[1, 2])

    with pytest.raises(ValueError, match="Expected 1D array"):
        model.score_sample([[1, 2]])


def test_score_sample_rejects_wrong_number_of_features() -> None:
    model = SimpleLinearRegression(coefficients=[1, 2])

    with pytest.raises(ValueError, match="Expected 2 features, got 1"):
        model.score_sample([1])