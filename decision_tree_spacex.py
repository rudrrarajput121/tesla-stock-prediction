import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------
# Load SpaceX prediction data
# -----------------------

df = pd.read_csv("spacex_prediction_data.csv")

print(df.head())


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
# Train Decision Tree model
# -----------------------

model = DecisionTreeRegressor(
    random_state=42
)

model.fit(
    X_train,
    y_train
)


# -----------------------
# Predictions
# -----------------------

predictions = model.predict(X_test)


# -----------------------
# Evaluation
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


print("\n----- SpaceX Decision Tree Results -----")

print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²  : {r2:.4f}")


# -----------------------
# Graph
# -----------------------

plt.figure(figsize=(10,6))

plt.plot(
    y_test.values,
    label="Actual SpaceX Price"
)

plt.plot(
    predictions,
    label="Predicted SpaceX Price"
)


plt.title(
    "Decision Tree: Tesla → SpaceX Prediction"
)

plt.xlabel("Test Samples")
plt.ylabel("SPCX Close Price")

plt.legend()

plt.show()