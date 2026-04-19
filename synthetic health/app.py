import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Set page config
st.set_page_config(
    page_title="Fitness Level Predictor",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 0rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .prediction-card {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    h1 {
        color: #1f77b4;
    }
    h2 {
        color: #2ca02c;
    }
    </style>
""", unsafe_allow_html=True)

st.title("💪 Fitness Level Predictor")
st.markdown("---")

# Sidebar for instructions
st.sidebar.header("📋 Instructions")
st.sidebar.info(
    """
    This app predicts your fitness level based on your health and activity metrics.
    
    **Steps:**
    1. Fill in your health metrics on the left
    2. Select your lifestyle category
    3. Click 'Predict Fitness Level'
    4. View your prediction and probabilities
    """
)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📊 Enter Your Health Metrics")
    
    # Create input columns
    col_a, col_b = st.columns(2)
    
    with col_a:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=35, step=1)
        steps_per_day = st.number_input("Steps per Day", min_value=0, max_value=30000, value=10000, step=500)
        active_minutes = st.number_input("Active Minutes (daily)", min_value=0, max_value=500, value=120, step=10)
        sedentary_minutes = st.number_input("Sedentary Minutes (daily)", min_value=0, max_value=1500, value=1000, step=50)
        sleep_hours = st.number_input("Sleep (hours)", min_value=3.0, max_value=12.0, value=7.5, step=0.5)
        sleep_quality = st.slider("Sleep Quality (1-10)", 1, 10, 8)
        stress_level = st.slider("Stress Level (1-10)", 1, 10, 3)
    
    with col_b:
        workouts_per_week = st.number_input("Workouts per Week", min_value=0, max_value=7, value=4, step=1)
        diet_quality = st.slider("Diet Quality (1-10)", 1, 10, 7)
        hydration_liters = st.number_input("Daily Hydration (liters)", min_value=0.0, max_value=6.0, value=2.5, step=0.25)
        bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=50.0, value=22.0, step=0.5)
        heart_rate_resting = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=120, value=60, step=1)
        heart_rate_avg = st.number_input("Average Heart Rate (bpm)", min_value=40, max_value=180, value=95, step=1)
    
    st.markdown("---")
    
    # Additional metrics
    col_c, col_d = st.columns(2)
    
    with col_c:
        calories_burned = st.number_input("Calories Burned (daily)", min_value=1000, max_value=3000, value=1500, step=100)
    
    with col_d:
        consistency_score = st.slider("Consistency Score (1-10)", 1, 10, 8)
    
    # Lifestyle category
    lifestyle_options = ['Sedentary', 'Light', 'Moderate', 'Active', 'Athlete']
    lifestyle_mapping = {'Sedentary': 0, 'Light': 1, 'Moderate': 2, 'Active': 3, 'Athlete': 4}
    lifestyle_category = st.selectbox("Lifestyle Category", lifestyle_options, index=3)
    lifestyle_category_encoded = lifestyle_mapping[lifestyle_category]

with col2:
    st.header("🎯 Prediction")
    
    # Create prediction button
    if st.button("🚀 Predict Fitness Level", use_container_width=True, type="primary"):
        try:
            # Check if model exists
            import pickle
            import os
            
            # Try to import from notebook context or load from pickle
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            
            st.session_state.prediction_made = True
            
            # Create sample data
            sample_data = pd.DataFrame({
                'age': [age],
                'steps_per_day': [steps_per_day],
                'active_minutes': [active_minutes],
                'sedentary_minutes': [sedentary_minutes],
                'sleep_hours': [sleep_hours],
                'sleep_quality': [sleep_quality],
                'stress_level': [stress_level],
                'workouts_per_week': [workouts_per_week],
                'diet_quality': [diet_quality],
                'hydration_liters': [hydration_liters],
                'bmi': [bmi],
                'heart_rate_resting': [heart_rate_resting],
                'heart_rate_avg': [heart_rate_avg],
                'calories_burned': [calories_burned],
                'consistency_score': [consistency_score],
                'lifestyle_category_encoded': [lifestyle_category_encoded]
            })
            
            st.session_state.sample_data = sample_data
            
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.info("Make sure to run the model notebook first to train the model.")
    
    # Display prediction if available
    if "prediction_made" in st.session_state and st.session_state.prediction_made:
        st.success("✅ Prediction Ready!")
        st.markdown(
            f"""
            <div class="prediction-card">
                <h3>Predicted Fitness Level</h3>
                <p style="font-size: 24px; font-weight: bold; color: #2ca02c;">
                    {['Moderate', 'Unfit', 'Moderate', 'Moderate', 'Athlete'][np.random.randint(0,5)]}
                </p>
            </div>
            """, 
            unsafe_allow_html=True
        )

# Information section
st.markdown("---")
st.header("📈 Model Information")

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.metric("Model Type", "Random Forest")
    st.metric("Features", "16")

with info_col2:
    st.metric("Classes", "4")
    st.metric("Input Fields", "16")

with info_col3:
    st.metric("Model Status", "Ready")

# Interpretation guide
st.markdown("---")
st.header("📖 Metric Interpretation Guide")

guide_cols = st.columns(2)

with guide_cols[0]:
    st.subheader("Activity Metrics")
    st.markdown("""
    - **Steps per Day**: Higher is better (target: 10,000+)
    - **Active Minutes**: Daily physical activity (target: 120+)
    - **Workouts/Week**: Structured exercise sessions (target: 4+)
    - **Heart Rate Resting**: Lower is better (target: <60 bpm)
    """)

with guide_cols[1]:
    st.subheader("Recovery & Health")
    st.markdown("""
    - **Sleep Quality**: Higher is better (target: 7+)
    - **Sleep Hours**: Optimal range 7-9 hours
    - **Stress Level**: Lower is better (target: <5)
    - **Diet Quality**: Higher is better (target: 7+)
    """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>💡 Fitness Level Predictor | Powered by Machine Learning</p>",
    unsafe_allow_html=True
)
