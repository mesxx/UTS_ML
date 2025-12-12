import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# load dataset
df = pd.read_csv('./dataset/iris.csv')

# pisahkan variabel fitur dan variabel target
X = df[['sepal.length', 'sepal.width', 'petal.length', 'petal.width']]
y = df['variety']

# split data untuk training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# buat model Naïve Bayes (Gaussian)
model = GaussianNB()

# latih model
model.fit(X_train, y_train)

# prediksi
y_pred = model.predict(X_test)

# print
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))