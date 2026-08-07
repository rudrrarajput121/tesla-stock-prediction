import yfinance as yf

spacex = yf.download("SPCX", start="2026-06-12")

print(spacex.head())
print(spacex.columns)