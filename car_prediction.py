import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("cardekho.csv")  # replace with your CSV filename

# -----------------------------
# 2. Inspect
# -----------------------------
print(df.head())
print(df.info())
print(df.isnull().sum())

# Drop rows with nulls for simplicity
df = df.dropna()

# -----------------------------
# 3. Extract brand from name (optional)
# -----------------------------
df['brand'] = df['name'].apply(lambda x: x.split()[0])

# -----------------------------
# 4. Encode categorical columns
# -----------------------------
categorical_cols = ['brand', 'fuel', 'seller_type', 'transmission', 'owner']

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# -----------------------------
# 5. Features and target
# -----------------------------
X = df[['brand', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 
        'owner', 'mileage(km/ltr/kg)', 'engine']]
y = df['selling_price']

# Save feature columns
feature_columns = X.columns
joblib.dump(feature_columns, "feature_columns.pkl")

# -----------------------------
# 6. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# -----------------------------
# 7. Train RandomForest model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    random_state=42
)
model.fit(X_train, y_train)

# -----------------------------
# 8. Evaluate
# -----------------------------
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# -----------------------------
# 9. Save model and encoders
# -----------------------------
joblib.dump(model, "car_price_model.pkl")
for col, le in le_dict.items():
    joblib.dump(le, f"le_{col}.pkl")
