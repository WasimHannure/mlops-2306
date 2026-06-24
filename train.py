import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

df = pd.read_csv("data/sales.csv")

X = df[["day"]]
y = df["sales"]

model = LinearRegression()

model.fit(X,y)

prediction = model.prediction([[40]])

print(f"predicted sales for day 40: {prediction[0]}")

joblib.dump(model,"sales_model.pkl")

print("Model Trained")