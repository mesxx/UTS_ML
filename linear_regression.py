import pandas as pd
from sklearn.linear_model import LinearRegression

# load dataset
df = pd.read_csv('./dataset/Social_Network_Ads.csv')

# memasukkan variabel Age(X) dan EstimatedSalary(y)
X = df[['Age']]
y = df['EstimatedSalary']

# buat model linear regression
model = LinearRegression()

# latih model
model.fit(X, y)

# print
print("y: (Data variable EstimatedSalary)")
print("x: (Data variable Age)")
print("a:", model.intercept_)
print("b:", model.coef_[0])