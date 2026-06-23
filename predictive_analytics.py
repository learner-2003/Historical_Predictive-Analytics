import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, root_mean_squared_error

df = pd.read_csv("historical_sales_1800_2026.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

X = df[['Year']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)


print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))

future_years = pd.DataFrame({
    'Year': [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035, 2036, 2037, 2038, 2039, 2040]
})

future_predictions = model.predict(future_years)

forecast = pd.DataFrame({
    'Year': future_years['Year'],
    'PredictedSales': future_predictions.astype(int)
})

print("\nFuture Sales Forecast")
print(forecast)

plt.figure(figsize=(12, 6))

plt.scatter(
    df['Year'],
    df['Sales'],
    label='Historical Data'
)

plt.plot(
    df['Year'],
    model.predict(X),
    linewidth=2,
    label='Regression Line'
)

plt.scatter(
    future_years['Year'],
    future_predictions,
    marker='x',
    s=100,
    label='Forecast'
)

plt.title("Sales Forecast Using Historical Data")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.show()

forecast.to_csv("sales_forecast.csv", index=False)

print("\nForecast saved as sales_forecast.csv")