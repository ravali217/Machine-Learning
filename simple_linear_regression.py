import seaborn as sns
import pandas as pd
df=sns.load_dataset("tips")
df.head()

df.info()
df.describe()
import matplotlib.pyplot as plt
plt.scatter(df["total_bill"],df["tip"])
plt.xlabel("total bills")
plt.ylabel("tip")
plt.title("total bills vs tip")
plt.show()


x=df[["total_bill"]]
y=df["tip"]
# 5. train-test split
# why..?
# a model must perform well on unseen data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x ,y,test_size=0.2,random_state=42)
print(x_train)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# model
model = LinearRegression()
model.fit(x_train_scaled, y_train)

print("Slope (m):", model.coef_[0])
print("Intercept (c):", model.intercept_)

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

# prediction
y_pred = model.predict(x_test_scaled)

# r2 score
r2 = r2_score(y_test, y_pred)
print("R2:", r2)

# mse & rmse
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)
y_pred=model.predict(x_test_scaled)
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

# prediction
y_pred = model.predict(x_test_scaled)

# r2 score
r2 = r2_score(y_test, y_pred)
print("R2:", r2)

# mse & rmse
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)
import matplotlib.pyplot as plt

plt.scatter(x, y)
plt.plot(
    x,
    model.predict(scaler.transform(x)),
    color="red"
)
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("Linear Regression Best Fit Line")
plt.show()
bill_amount=float(input("enter the bill amount:"))
bill_scaled=scaler.transform([[bill_amount]])
predicted_tip=model.predict(bill_scaled)
print(f"predicted tip:,{predicted_tip[0]: .2f}")
