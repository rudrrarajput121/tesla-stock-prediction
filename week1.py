import yfinance as yf

tesla = yf.download("TSLA", start="2015-01-01")

print(tesla.head())

tesla.to_csv("tesla_stock_data.csv")
print(tesla.shape)
print(tesla.describe())