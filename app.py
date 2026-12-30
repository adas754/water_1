import streamlit as st
import pandas as pd
import numpy as np
import pickle


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Waterproof Coating Predictor",
    page_icon="🏗️",
    layout="wide"
)


# ==========================================
# 2. Custom Outlier Handler
# ==========================================

class OutlierHandler:

    def fit(self, X, y=None):

        Q1 = np.percentile(X, 25, axis=0)

        Q3 = np.percentile(X, 75, axis=0)

        IQR = Q3 - Q1

        self.lower_limit = Q1 - 1.5 * IQR

        self.upper_limit = Q3 + 1.5 * IQR

        return self

    def transform(self, X):

        X = np.clip(
            X,
            self.lower_limit,
            self.upper_limit
        )

        return X


# ==========================================
# 3. Load Machine Learning Model
# ==========================================

@st.cache_resource
def load_model():

    with open(
        "best_coating_durability_model.pkl",
        "rb"
    ) as file:

        model = pickle.load(file)

    return model


try:

    model = load_model()

except Exception as e:

    st.error(f"Model Loading Error: {e}")

    st.stop()


# ==========================================
# 4. Custom CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #183153;
}

.subtitle {
    font-size: 16px;
    color: #64748b;
}

.result-card {
    background: linear-gradient(135deg, #183153, #2563a6);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-top: 20px;
}

.result-number {
    font-size: 48px;
    font-weight: bold;
}

div.stButton > button {
    background-color: #2563a6;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. Header
# ==========================================

st.markdown(
    '<div class="main-title">Waterproof Coating Life Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict the expected durability of waterproof coatings using Machine Learning.</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 6. Sidebar
# ==========================================

st.sidebar.title("About Project")

st.sidebar.write("""
This application predicts the expected
lifetime of waterproof coatings.

**Prediction Target:**

Coating_Durability_Days

**Model:**

Regression Model
""")

st.sidebar.divider()

st.sidebar.info(
    "Enter coating properties and environmental conditions to predict coating durability."
)


# ==========================================
# 7. Input Form
# ==========================================

st.markdown("## Coating Information")

with st.form("coating_form"):

    # --------------------------------------
    # Material and Coating Details
    # --------------------------------------

    st.markdown("### 1. Material and Coating Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        material = st.selectbox(
            "Material Type",
            [
                "Concrete",
                "Steel",
                "Wood",
                "Brick",
                "Masonry",
                "Cement Board",
                "Fiber Cement"
            ]
        )

    with col2:

        coating = st.selectbox(
            "Coating Type",
            [
                "Polyurethane",
                "Epoxy",
                "Acrylic",
                "Silicone",
                "Polyurea",
                "Cementitious",
                "Bituminous",
                "Silane-Siloxane"
            ]
        )

    with col3:

        thickness = st.number_input(
            "Coating Thickness (µm)",
            min_value=40.0,
            max_value=600.0,
            value=220.0
        )


    # --------------------------------------
    # Water Resistance Properties
    # --------------------------------------

    st.markdown("### 2. Water Resistance Properties")

    col1, col2, col3 = st.columns(3)

    with col1:

        water_absorption = st.number_input(
            "Water Absorption (%)",
            min_value=0.0,
            max_value=18.0,
            value=3.0
        )

        contact_angle = st.number_input(
            "Contact Angle (Degree)",
            min_value=35.0,
            max_value=165.0,
            value=105.0
        )

    with col2:

        permeability = st.number_input(
            "Water Permeability Index",
            min_value=1.0,
            max_value=95.0,
            value=25.0
        )

        moisture = st.number_input(
            "Moisture Content (%)",
            min_value=0.5,
            max_value=30.0,
            value=9.0
        )

    with col3:

        crack = st.number_input(
            "Crack Width (mm)",
            min_value=0.0,
            max_value=2.5,
            value=0.2
        )

        immersion = st.number_input(
            "Water Immersion (Hours)",
            min_value=0,
            max_value=1500,
            value=100
        )


    # --------------------------------------
    # Environmental Conditions
    # --------------------------------------

    st.markdown("### 3. Environmental Conditions")

    col1, col2, col3 = st.columns(3)

    with col1:

        exposure = st.number_input(
            "Exposure Time (Hours)",
            min_value=0,
            max_value=5000,
            value=1000
        )

        uv = st.number_input(
            "UV Exposure (Hours)",
            min_value=0,
            max_value=6000,
            value=1000
        )

    with col2:

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-5.0,
            max_value=60.0,
            value=28.0
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=15.0,
            max_value=100.0,
            value=65.0
        )

    with col3:

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=100.0
        )

        chemical = st.selectbox(
            "Chemical Exposure Level",
            [
                "None",
                "Low",
                "Medium",
                "High"
            ]
        )


    # --------------------------------------
    # Mechanical and Application Properties
    # --------------------------------------

    st.markdown("### 4. Mechanical and Application Properties")

    col1, col2, col3 = st.columns(3)

    with col1:

        compressive = st.number_input(
            "Compressive Strength (MPa)",
            min_value=5.0,
            max_value=100.0,
            value=38.0
        )

        adhesion = st.number_input(
            "Adhesion Strength (MPa)",
            min_value=0.3,
            max_value=8.0,
            value=2.8
        )

    with col2:

        abrasion = st.number_input(
            "Abrasion Resistance",
            min_value=80.0,
            max_value=1500.0,
            value=650.0
        )

        curing = st.number_input(
            "Curing Time (Hours)",
            min_value=4.0,
            max_value=240.0,
            value=72.0
        )

    with col3:

        layers = st.selectbox(
            "Number of Coating Layers",
            [1, 2, 3, 4]
        )

        surface = st.selectbox(
            "Surface Preparation",
            [
                "Untreated",
                "Cleaning",
                "Mechanical Grinding",
                "Abrasive Blasting",
                "Primer Applied"
            ]
        )

        maintenance = st.number_input(
            "Maintenance Frequency (Per Year)",
            min_value=0,
            max_value=12,
            value=2
        )


    # --------------------------------------
    # Predict Button
    # --------------------------------------

    st.write("")

    predict_button = st.form_submit_button(
        "Predict Coating Durability",
        use_container_width=True
    )


# ==========================================
# 8. Prediction
# ==========================================

if predict_button:

    input_data = pd.DataFrame({

        "Material_Type": [material],

        "Coating_Type": [coating],

        "Coating_Thickness_um": [thickness],

        "Water_Absorption_pct": [water_absorption],

        "Contact_Angle_deg": [contact_angle],

        "Water_Permeability_index": [permeability],

        "Moisture_Content_pct": [moisture],

        "Crack_Width_mm": [crack],

        "Exposure_Time_hours": [exposure],

        "Compressive_Strength_MPa": [compressive],

        "UV_Exposure_Hours": [uv],

        "Temperature_Celsius": [temperature],

        "Humidity_pct": [humidity],

        "Rainfall_mm": [rainfall],

        "Water_Immersion_Hours": [immersion],

        "Chemical_Exposure_Level": [chemical],

        "Adhesion_Strength_MPa": [adhesion],

        "Abrasion_Resistance": [abrasion],

        "Curing_Time_Hours": [curing],

        "Number_of_Coating_Layers": [layers],

        "Surface_Preparation": [surface],

        "Maintenance_Frequency": [maintenance]

    })


    # --------------------------------------
    # Run Prediction
    # --------------------------------------

    try:

        prediction = model.predict(input_data)[0]

        prediction = max(0, prediction)

        years = prediction / 365

        months = prediction / 30.44


        # ----------------------------------
        # Success Message
        # ----------------------------------

        st.success("Prediction Completed Successfully!")


        # ----------------------------------
        # Result Card
        # ----------------------------------

        st.markdown(
            f"""
            <div class="result-card">

                <div>Predicted Coating Durability</div>

                <div class="result-number">
                    {prediction:,.0f}
                </div>

                <div>Days</div>

            </div>
            """,
            unsafe_allow_html=True
        )


        # ----------------------------------
        # Metrics
        # ----------------------------------

        st.write("")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Lifetime in Years",
            f"{years:.2f} Years"
        )

        col2.metric(
            "Lifetime in Months",
            f"{months:.1f} Months"
        )

        col3.metric(
            "Lifetime in Days",
            f"{prediction:,.0f} Days"
        )


        # ----------------------------------
        # Prediction Summary
        # ----------------------------------

        st.markdown("### Prediction Summary")

        summary = pd.DataFrame({

            "Property": [
                "Material",
                "Coating",
                "Thickness",
                "Surface Preparation",
                "Coating Layers",
                "Chemical Exposure",
                "Predicted Lifetime"
            ],

            "Value": [
                material,
                coating,
                f"{thickness} µm",
                surface,
                layers,
                chemical,
                f"{prediction:.0f} Days"
            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


        # ----------------------------------
        # Download Prediction
        # ----------------------------------

        st.download_button(
            label="Download Prediction Report",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="coating_prediction_report.csv",
            mime="text/csv"
        )

        st.caption(
            "This prediction is an estimate based on a synthetic training dataset, "
            "not a guaranteed real-world coating lifetime."
        )


    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ==========================================
# 9. Footer
# ==========================================

st.divider()

st.markdown(
    """
    <center>
        Waterproof Coating Durability Prediction
        <br>
        Machine Learning Regression Project
    </center>
    """,
    unsafe_allow_html=True
)
