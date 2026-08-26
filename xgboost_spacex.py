import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------
# Load Tesla + SpaceX data
# -----------------------

df = pd.read_csv("spacex_prediction_data.csv")


# -----------------------
# Features and target
# -----------------------

X = df[
    [
        "TSLA_Close",
        "TSLA_High",
        "TSLA_Low",
        "TSLA_Open",
        "TSLA_Volume"
    ]
]

y = df["SPCX_Close"]


# -----------------------
# Train/Test split
# -----------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------
# Create XGBoost model
# -----------------------

model = XGBRegressor(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)


# -----------------------
# Train model
# -----------------------

model.fit(
    X_train,
    y_train
)


# -----------------------
# Make predictions
# -----------------------

predictions = model.predict(X_test)


# -----------------------
# Evaluate model
# -----------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(
    y_test,
    predictions
)


print("\n----- SpaceX XGBoost Results -----")

print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²  : {r2:.4f}")


# -----------------------
# Feature Importance
# -----------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance.to_string(index=False))


# -----------------------
# Graph
# -----------------------

plt.figure(figsize=(10, 6))

plt.plot(
    y_test.values,
    label="Actual SpaceX Price"
)

plt.plot(
    predictions,
    label="Predicted SpaceX Price"
)

plt.title("XGBoost: Tesla → SpaceX Prediction")
plt.xlabel("Test Samples")
plt.ylabel("SPCX Close Price")

plt.legend()

plt.show()
