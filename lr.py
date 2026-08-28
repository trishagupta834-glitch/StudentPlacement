import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def linear_regression(X, y):
    # Split dataset into train and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Initialize and fit model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Extract slope (m) and intercept (c)
    m_values = dict(zip(X.columns, model.coef_))
    c_value = float(model.intercept_)

    # Build evaluation DataFrame: X features, Actual y, Predicted y, Error
    eval_df = X_test.copy()
    eval_df["Actual_y"] = y_test.values
    eval_df["Predicted_y"] = np.round(y_pred, 4)
    eval_df["Error"] = np.round(y_test.values - y_pred, 4)

    # Render table preview as HTML
    predictions_table = eval_df.head(10).to_html(
        classes="table table-bordered table-striped text-center align-middle",
        index=False
    )

    return mae, mse, rmse, r2, m_values, c_value, predictions_table