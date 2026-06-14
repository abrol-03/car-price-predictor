import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("rf_model.pkl")

model = load_model()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.big-font{
    font-size:52px !important;
    font-weight:800;
}

.sub-font{
    font-size:20px !important;
    color:#B0B0B0;
}

.pred-box{
    background:linear-gradient(
        135deg,
        #1E293B,
        #0F172A
    );

    padding:35px;
    border-radius:20px;
    text-align:center;

    border:1px solid #334155;
}

.metric-card{
    background:#111827;
    padding:10px;
    border-radius:15px;
}

.hero-box{
    background:#111827;
    padding:25px;
    border-radius:20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<p class="big-font">🚗 AI Car Price Predictor</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-font">Machine Learning Powered Vehicle Valuation System</p>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# HERO SECTION
# ==========================================

left, right = st.columns([1.4,1])

with left:

    st.markdown("""
    ### Smart Used Car Valuation

    Get instant AI-powered used car price estimates.

    #### Features

    ✅ Random Forest Regression

    ✅ Data Cleaning & Outlier Handling

    ✅ Feature Engineering

    ✅ Real-Time Prediction

    ✅ Downloadable Prediction Report
    """)

with right:

    st.image(
        "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=900",
        width=450
    )

st.divider()

# ==========================================
# INPUT SECTION
# ==========================================

col1, col2 = st.columns(2)

with col1:

    company = st.selectbox(
        "🏭 Company",
        [
            "Maruti",
            "Hyundai",
            "Honda",
            "Toyota",
            "Mahindra",
            "Ford",
            "Tata",
            "Chevrolet",
            "Skoda",
            "Volkswagen"
        ]
    )

    fuel = st.selectbox(
        "⛽ Fuel Type",
        [
            "Petrol",
            "Diesel",
            "LPG"
        ]
    )

with col2:

    kms = st.number_input(
        "🛣️ Kilometers Driven",
        min_value=0,
        max_value=500000,
        value=50000,
        step=1000
    )

    age = st.slider(
        "📅 Car Age (Years)",
        min_value=0,
        max_value=25,
        value=5
    )

# ==========================================
# PREDICTION BUTTON
# ==========================================

if st.button(
    "🔍 Predict Price",
    use_container_width=True
):

    input_df = pd.DataFrame({
        "company": [company],
        "fuel_type": [fuel],
        "kms_driven": [kms],
        "car_age": [age]
    })

    prediction = model.predict(input_df)[0]

    lower = prediction * 0.90
    upper = prediction * 1.10

    st.divider()

    # ==========================================
    # PREDICTION CARD
    # ==========================================

    st.markdown(
        f"""
        <div class="pred-box">

        <h2>Estimated Market Value</h2>

        <h1 style="
        color:#22C55E;
        font-size:60px;
        ">
        ₹ {prediction:,.0f}
        </h1>

        <h4>
        Expected Range
        </h4>

        <h3>
        ₹ {lower:,.0f}
        -
        ₹ {upper:,.0f}
        </h3>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # ==========================================
    # METRICS
    # ==========================================

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted Price",
        f"₹ {prediction:,.0f}"
    )

    c2.metric(
        "Car Age",
        f"{age} Years"
    )

    c3.metric(
        "KM Driven",
        f"{kms:,}"
    )

    st.write("")

    # ==========================================
    # CATEGORY
    # ==========================================

    if prediction < 300000:
        st.success("🚘 Budget Segment Vehicle")

    elif prediction < 800000:
        st.info("🚗 Mid Range Segment Vehicle")

    else:
        st.warning("🏎️ Premium Segment Vehicle")

    # ==========================================
    # DOWNLOAD REPORT
    # ==========================================

    report = f"""
CAR PRICE PREDICTION REPORT

Company: {company}
Fuel Type: {fuel}
Kilometers Driven: {kms:,}
Car Age: {age} Years

Predicted Price:
₹ {prediction:,.0f}

Expected Price Range:
₹ {lower:,.0f} - ₹ {upper:,.0f}
"""

    st.download_button(
        label="📄 Download Prediction Report",
        data=report,
        file_name="car_price_report.txt",
        mime="text/plain"
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

st.divider()

with st.expander("📘 About This Project"):

    st.markdown("""
### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Random Forest Regression

### Machine Learning Workflow

✅ Data Cleaning

✅ Missing Value Treatment

✅ Outlier Removal

✅ Feature Engineering

✅ Model Training

✅ Model Evaluation

✅ Deployment

### Features Used

- Company
- Fuel Type
- Kilometers Driven
- Car Age
""")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Built by Arjun Abrol | B.Tech CSE | Machine Learning Project"
)