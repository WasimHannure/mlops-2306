import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

df = pd.read_csv("data/sales.csv")

X = df[["day"]]
y = df["sales"]

model = LinearRegression()

model.fit(X,y)

joblib.dump(model,"sales_model.pkl")

print("Model Trained")