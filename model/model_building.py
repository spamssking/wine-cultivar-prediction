import pickle
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Wine dataset
data = load_wine()

df = pd.DataFrame(data.data, columns=data.feature_names)
df['cultivar'] = data.target  # target variable

# 2. Feature selection (select 6 features)
features = [
    "alcohol",
    "malic_acid",
    "ash",
    "flavanoids",
    "color_intensity",
    "proline"
]
target = "cultivar"

X = df[features]
y = df[target]

# 3. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 5. Train model
model = LogisticRegression(max_iter=5000, multi_class='multinomial')
model.fit(X_train, y_train)

# 6. Evaluate model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 7. Save model and scaler
with open("wine_cultivar_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)

print("Wine cultivar model saved successfully.")
