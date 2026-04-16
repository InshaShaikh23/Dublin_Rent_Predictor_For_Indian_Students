import pandas as pd
import joblib

# =========================
# 🔥 LOAD MODEL & COLUMNS
# =========================

model = joblib.load("../models/rent_model.pkl")
columns = joblib.load("../models/columns.pkl")

# =========================
# 🔥 USER INPUT (CHANGE THIS LATER FOR UI)
# =========================

bedrooms = 2
bathrooms = 1
furnish = "Furnished"
property_type = "Apartment"
location = "Dublin 8"
latitude = 53.3498
longitude = -6.2603

# =========================
# 🔥 FEATURE ENGINEERING (SAME AS TRAINING)
# =========================

rooms = bedrooms + bathrooms

# Create input dictionary
input_data = {
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'rooms': rooms,
    'latitude': latitude,
    'longitude': longitude
}

# Add one-hot fields manually
for col in columns:
    if col not in input_data:
        input_data[col] = 0

# Activate correct categories
zone_col = f"zone_{location}"
furnish_col = f"furnish_{furnish}"
property_col = f"property_type_{property_type}"

if zone_col in input_data:
    input_data[zone_col] = 1

if furnish_col in input_data:
    input_data[furnish_col] = 1

if property_col in input_data:
    input_data[property_col] = 1

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# Ensure Input looks exactly like training data
input_df = input_df[columns]

# =========================
# 🔥 PREDICTION
# =========================

predicted_rent = model.predict(input_df)[0]

# =========================
# 🔥 ADVISOR SYSTEM 🔥
# =========================

import pandas as pd

df = pd.read_csv("../data/Dublin_Rental_Dataset.csv")

# -------------------------
# 🔥 CLEAN DATA
# -------------------------

df['price'] = df['price'].str.replace('€', '', regex=False)
df['price'] = df['price'].str.replace(',', '', regex=False)
df['price'] = df['price'].str.replace(' Per month', '', regex=False)
df['price'] = pd.to_numeric(df['price'], errors='coerce')

df['bedroom'] = pd.to_numeric(df['bedroom'], errors='coerce')
df['bathroom'] = pd.to_numeric(df['bathroom'], errors='coerce')

# Extract Dublin zone
df['zone'] = df['address'].str.extract(r'(Dublin \d+)')

df = df.dropna()

# -------------------------
# 🔥 FILTER SIMILAR PROPERTIES (BETTER)
# -------------------------

# Same area + similar size
similar = df[
    (df['zone'] == location) &
    (df['bedroom'] >= bedrooms - 1) &
    (df['bedroom'] <= bedrooms + 1)
]

# If too few → fallback
if len(similar) < 10:
    similar = df

# 🔥 REMOVE OUTLIERS (IMPORTANT)
similar = similar[
    similar['price'] < similar['price'].quantile(0.90)
]

# -------------------------
# 🔥 MARKET ANALYSIS
# -------------------------

avg_rent = similar['price'].mean()

# -------------------------
# 🔥 CLEAN OUTPUT (USER FRIENDLY)
# -------------------------

print("\n🏠 RENT ANALYSIS")
print("------------------------")

print(f"💰 Predicted Rent: €{round(predicted_rent)}")
print(f"📊 Area Average: €{round(avg_rent)}")

# -------------------------
# 🔥 DECISION
# -------------------------

if predicted_rent < avg_rent * 0.85:
    status = "🔥 Great Deal"
elif predicted_rent <= avg_rent * 1.1:
    status = "⚖️ Fair Price"
else:
    status = "⚠️ Overpriced"

print(f"📌 Verdict: {status}")

# -------------------------
# 🔥 SIMPLE INSIGHT
# -------------------------

diff = round(predicted_rent - avg_rent)

if diff < 0:
    print(f"💸 You save €{abs(diff)} compared to similar homes")
else:
    print(f"💰 You pay €{diff} more than similar homes")