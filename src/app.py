import streamlit as st
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import re
import os

# Get the project root directory (parent of src)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Page configuration
st.set_page_config(
    page_title="🏠 Irish Rent Predictor",
    page_icon="🇮🇪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stButton > button {
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #ff6b6b;
        color: white;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
    }
    .verdict-card {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .good-deal {
        background-color: #28a745;
        color: white;
    }
    .fair-price {
        background-color: #ffc107;
        color: #333;
    }
    .overpriced {
        background-color: #dc3545;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# 🔥 HELPER FUNCTION TO CLEAN PRICE
# =========================
def clean_price(price_str):
    """Convert price string to monthly numeric value"""
    if pd.isna(price_str):
        return None
    
    price_str = str(price_str)
    
    # Extract numeric value
    numbers = re.findall(r'[\d,]+', price_str)
    if not numbers:
        return None
    
    # Remove commas and convert to float
    value = float(numbers[0].replace(',', ''))
    
    # Check if weekly
    if 'week' in price_str.lower():
        # Convert weekly to monthly (multiply by 4.33)
        value = value * 4.33
    
    return value

# =========================
# 🔥 LOAD MODEL & COLUMNS
# =========================
@st.cache_resource
def load_model_and_columns():
    try:
        model_path = os.path.join(PROJECT_ROOT, "models", "rent_model.pkl")
        columns_path = os.path.join(PROJECT_ROOT, "models", "columns.pkl")
        
        model = joblib.load(model_path)
        columns = joblib.load(columns_path)
        return model, columns
    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found! Please run train.py first to train the model.")
        st.info(f"Looking for: {os.path.join(PROJECT_ROOT, 'models', 'rent_model.pkl')}")
        st.stop()

@st.cache_data
def load_dataset():
    data_path = os.path.join(PROJECT_ROOT, "data", "Dublin_Rental_Dataset.csv")
    df = pd.read_csv(data_path)
    
    # Clean price column
    df['price_clean'] = df['price'].apply(clean_price)
    df = df.dropna(subset=['price_clean'])
    
    # Extract unique zones for dropdown
    df['zone'] = df['address'].str.extract(r'(Dublin \d+)')
    zones = sorted(df['zone'].dropna().unique())
    
    return df, zones

# Load everything
try:
    model, columns = load_model_and_columns()
    df, zones = load_dataset()
    
    # Calculate average rent for metrics
    avg_rent = df['price_clean'].mean()
    
except Exception as e:
    st.error(f"⚠️ Error loading files: {e}")
    st.info("Make sure you have run 'python src/train.py' first to train the model.")
    st.stop()

# =========================
# 🎨 SIDEBAR - About Section
# =========================
with st.sidebar:
    st.markdown("## 🇮🇪 Irish Rent Predictor")
    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown("""
    This tool helps **Indian students** estimate rental prices in Dublin, Ireland.
    
    **Why Ireland?**
    - 🎓 Top tech universities (TCD, UCD, DCU)
    - 💼 Google, Facebook, LinkedIn HQs
    - 🏠 Growing Indian student community
    
    **How it works:**
    1. Enter property details
    2. ML model predicts rent
    3. Compare with market average
    4. Get recommendation
    """)
    st.markdown("---")
    st.markdown("### 📞 Helpful Resources")
    st.markdown("""
    - 🏠 [Daft.ie](https://www.daft.ie)
    - 🎓 [Student Accommodation](https://www.studentaccommodation.ie)
    - 🚌 [Leap Card](https://about.leapcard.ie)
    """)

# =========================
# 🏠 MAIN UI
# =========================
st.title("🏠 Dublin Rent Predictor 🇮🇪")
st.markdown("*Made for Indian students planning to study/work in Ireland*")

# Hero section with stats
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📊 Properties Analyzed", f"{len(df):,}")
with col2:
    st.metric("💰 Avg. Monthly Rent", f"€{int(avg_rent):,}")
with col3:
    st.metric("📍 Areas Covered", f"{len(zones)}")

st.markdown("---")

# Input form
st.markdown("### 📝 Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input(
        "🛏️ Number of Bedrooms",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        help="How many bedrooms does the property have?"
    )
    
    bathrooms = st.number_input(
        "🚿 Number of Bathrooms",
        min_value=1,
        max_value=6,
        value=1,
        step=1,
        help="How many bathrooms?"
    )
    
    furnish = st.selectbox(
        "🪑 Furnishing Status",
        options=["Furnished", "Unfurnished", "Furnished or unfurnished"],
        help="Is the property furnished?"
    )
    # Normalize furnish value
    if furnish == "Furnished or unfurnished":
        furnish = "Furnished"

with col2:
    property_type = st.selectbox(
        "🏘️ Property Type",
        options=["Apartment", "House", "Flat", "Studio"],
        help="What type of property is it?"
    )
    
    location = st.selectbox(
        "📍 Dublin Area",
        options=zones,
        help="Which area of Dublin? Popular student areas: Dublin 1, 2, 4, 6, 8"
    )
    
    st.markdown("---")
    st.markdown("### 📍 Location Coordinates")
    st.info("💡 Approximate coordinates for the selected area will be used")
    
    # Set default coordinates based on zone
    zone_coords = {
        'Dublin 1': (53.3498, -6.2603),
        'Dublin 2': (53.3420, -6.2595),
        'Dublin 4': (53.3250, -6.2300),
        'Dublin 6': (53.3150, -6.2650),
        'Dublin 8': (53.3400, -6.2800),
        'Dublin 9': (53.3700, -6.2500),
        'Dublin 14': (53.2980, -6.2450),
        'Dublin 18': (53.2600, -6.2100),
    }
    
    lat, lon = zone_coords.get(location, (53.3500, -6.2600))
    
    latitude = st.number_input("Latitude", value=lat, format="%.6f")
    longitude = st.number_input("Longitude", value=lon, format="%.6f")

# Predict button
st.markdown("---")
predict_btn = st.button("🔮 Predict Rent & Analyze Market", use_container_width=True)

# =========================
# 🔥 PREDICTION & ADVISOR LOGIC
# =========================
if predict_btn:
    with st.spinner("Analyzing market data..."):
        try:
            # Feature engineering
            rooms = bedrooms + bathrooms
            
            # Create input dictionary
            input_data = {
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'rooms': rooms,
                'latitude': latitude,
                'longitude': longitude
            }
            
            # Add one-hot fields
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
            input_df = input_df[columns]
            
            # Predict
            predicted_rent = model.predict(input_df)[0]
            
            # =========================
            # 🔥 MARKET ANALYSIS
            # =========================
            # Convert bedroom column to numeric
            df['bedroom'] = pd.to_numeric(df['bedroom'], errors='coerce')
            
            # Filter similar properties
            similar = df[
                (df['zone'] == location) &
                (df['bedroom'] >= bedrooms - 1) &
                (df['bedroom'] <= bedrooms + 1)
            ]
            
            if len(similar) < 10:
                similar = df
            
            # Remove outliers
            similar = similar[similar['price_clean'] < similar['price_clean'].quantile(0.90)]
            
            if len(similar) > 0:
                avg_rent_area = similar['price_clean'].mean()
                similar_count = len(similar)
            else:
                avg_rent_area = avg_rent
                similar_count = 0
            
            # =========================
            # 🔥 DISPLAY RESULTS
            # =========================
            st.markdown("## 📊 Analysis Results")
            st.markdown("---")
            
            # Result cards
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="result-card">
                    <h3 style="margin:0; color:white;">💰 Predicted Rent</h3>
                    <h1 style="margin:0; font-size:3rem;">€{int(predicted_rent):,}</h1>
                    <p style="margin:0;">per month</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="result-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                    <h3 style="margin:0; color:white;">📊 Area Average</h3>
                    <h1 style="margin:0; font-size:3rem;">€{int(avg_rent_area):,}</h1>
                    <p style="margin:0;">per month in {location}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Verdict
            st.markdown("### 🎯 Market Verdict")
            
            diff_percent = (predicted_rent - avg_rent_area) / avg_rent_area * 100
            
            if predicted_rent < avg_rent_area * 0.85:
                status = "🔥 Great Deal"
                color_class = "good-deal"
                icon = "✅"
                message = f"This property is €{int(avg_rent_area - predicted_rent):,} ({int(abs(diff_percent))}%) cheaper than similar homes! Great value for money."
            elif predicted_rent <= avg_rent_area * 1.1:
                status = "⚖️ Fair Price"
                color_class = "fair-price"
                icon = "📌"
                message = f"This property is priced close to market average. Reasonable deal."
            else:
                status = "⚠️ Overpriced"
                color_class = "overpriced"
                icon = "⚠️"
                message = f"This property is €{int(predicted_rent - avg_rent_area):,} ({int(diff_percent)}%) more expensive than similar homes. Consider negotiating."
            
            st.markdown(f"""
            <div class="verdict-card {color_class}">
                <h2>{icon} {status}</h2>
                <p>{message}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # =========================
            # 🔥 SIMILAR PROPERTIES TABLE
            # =========================
            st.markdown("### 🏠 Similar Properties in Area")
            
            if similar_count > 0:
                st.markdown(f"*Based on {similar_count} similar properties in {location}*")
                
                similar_display = similar[['address', 'bedroom', 'bathroom', 'price_clean']].head(10).copy()
                similar_display.columns = ['Address', 'Beds', 'Baths', 'Monthly Rent (€)']
                similar_display['Monthly Rent (€)'] = similar_display['Monthly Rent (€)'].round(0).astype(int)
                
                st.dataframe(similar_display, use_container_width=True)
            else:
                st.info(f"No similar properties found in {location}. Showing general market data.")
            
            # =========================
            # 🔥 STUDENT TIPS
            # =========================
            st.markdown("---")
            st.markdown("### 💡 Tips for Indian Students")
            
            tips_col1, tips_col2, tips_col3 = st.columns(3)
            
            area_tips = {
                'Dublin 1': "Budget-friendly, near city centre, good transport",
                'Dublin 2': "Premium area, near Trinity College, expensive",
                'Dublin 4': "Nice area, near UCD, mid to high range",
                'Dublin 6': "Family-friendly, near Rathmines, mid-range",
                'Dublin 8': "Trendy area, near Guinness, affordable",
                'Dublin 9': "Near DCU, budget-friendly",
                'Dublin 14': "UCD nearby, good value",
                'Dublin 18': "Sandyford area, tech hub, mid-range"
            }
            
            with tips_col1:
                st.info(f"**📍 {location} Info**\n\n{area_tips.get(location, 'Good student area')}")
            
            with tips_col2:
                st.info("**📝 What's Included?**\n\n• Check for bills included\n• Furnished vs Unfurnished\n• Deposit (usually 1 month)")
            
            with tips_col3:
                st.info("**🚌 Commute Tips**\n\n• Near LUAS/DART lines\n• 30-45 min to college\n• Student Leap Card saves 30-50%")
            
            # Extra insight
            st.markdown("---")
            st.caption(f"📈 Prediction based on {len(df)} properties | Last updated: {datetime.now().strftime('%B %d, %Y')}")
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")
            st.info("Please check that all inputs are valid and try again.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🇮🇪 <strong>Irish Rent Predictor</strong> | Built for Indian Students 🇮🇳</p>
    <p style="font-size: 0.8rem;">Prices are estimates. Always verify with actual listings on Daft.ie or Rent.ie</p>
</div>
""", unsafe_allow_html=True)