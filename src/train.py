import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Load dataset
df = pd.read_csv("../data/Dublin_Rental_Dataset.csv")

# Rename columns
df = df.rename(columns={
    'price': 'rent',
    'bedroom': 'bedrooms',
    'bathroom': 'bathrooms',
    'address': 'location',
    'property type': 'property_type'
})

# =========================
# 🔥 DATA CLEANING
# =========================

# Clean rent
df['rent'] = df['rent'].str.replace('€', '', regex=False)
df['rent'] = df['rent'].str.replace(',', '', regex=False)
df['rent'] = df['rent'].str.replace(' Per month', '', regex=False)
df['rent'] = pd.to_numeric(df['rent'], errors='coerce')

# Clean latitude & longitude
df['latitude'] = df['latitude'].astype(str).str.replace(',', '', regex=False)
df['longitude'] = df['longitude'].astype(str).str.replace(',', '', regex=False)

df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')

# Drop missing values
df = df.dropna()

# =========================
# 🔥 FEATURE ENGINEERING
# =========================

# Extract Dublin zone (important feature)
df['zone'] = df['location'].str.extract(r'(Dublin \d+)')

# Create new features
df['rooms'] = df['bedrooms'] + df['bathrooms']

# Remove extreme outliers (top 5%)
df = df[df['rent'] < df['rent'].quantile(0.95)]

# =========================
# 🔥 SELECT FEATURES
# =========================

df = df[['bedrooms', 'bathrooms', 'rooms', 'zone', 'furnish', 'property_type', 'latitude', 'longitude', 'rent']]

# One-hot encoding
df = pd.get_dummies(df, columns=['zone', 'furnish', 'property_type'])

# =========================
# 🔥 MODEL PREPARATION
# =========================

X = df.drop('rent', axis=1)
y = df['rent']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 🔥 MODEL (BOOSTING 🔥)
# =========================

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 🔥 EVALUATION
# =========================

pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, pred))
print("R2 Score:", r2_score(y_test, pred))

# =========================
# 💾 SAVE MODEL
# =========================

joblib.dump(model, "../models/rent_model.pkl")
joblib.dump(X.columns, "../models/columns.pkl")

print("Model trained & saved!")