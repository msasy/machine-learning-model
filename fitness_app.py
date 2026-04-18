import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

# Configure page
st.set_page_config(
    page_title="Fitness Level Predictor",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .prediction-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
    }
    .confidence-high {
        color: #2ecc71;
        font-weight: bold;
    }
    .confidence-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .confidence-low {
        color: #e74c3c;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load all saved models and preprocessing objects"""
    models_dir = 'saved_models'
    
    try:
        with open(os.path.join(models_dir, 'random_forest_model.pkl'), 'rb') as f:
            rf_model = pickle.load(f)
        
        with open(os.path.join(models_dir, 'logistic_regression_model.pkl'), 'rb') as f:
            lr_model = pickle.load(f)
        
        with open(os.path.join(models_dir, 'logistic_regression_smote_model.pkl'), 'rb') as f:
            lr_smote_model = pickle.load(f)
        
        with open(os.path.join(models_dir, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        
        with open(os.path.join(models_dir, 'label_encoder.pkl'), 'rb') as f:
            label_encoder = pickle.load(f)
        
        with open(os.path.join(models_dir, 'feature_info.pkl'), 'rb') as f:
            feature_info = pickle.load(f)
        
        return {
            'rf_model': rf_model,
            'lr_model': lr_model,
            'lr_smote_model': lr_smote_model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'feature_info': feature_info
        }
    except FileNotFoundError:
        st.error("⚠️ Models not found! Please ensure saved_models directory exists with trained models.")
        st.stop()

def get_confidence_color(confidence):
    """Return color based on confidence level"""
    if confidence > 0.7:
        return "🟢"
    elif confidence > 0.5:
        return "🟡"
    else:
        return "🔴"

def predict_fitness_level(input_data, models):
    """Make predictions using all three models"""
    try:
        # Prepare input data
        # Make a copy to avoid modifying original
        processed_data = input_data.copy()
        
        # Get feature names from training data
        feature_names = models['feature_info']['feature_names']
        categorical_features = models['feature_info']['categorical_features']
        
        # Handle categorical features with one-hot encoding
        for cat_feature in categorical_features:
            if cat_feature in processed_data.columns:
                # Get dummies for this categorical feature
                dummies = pd.get_dummies(processed_data[cat_feature], prefix=cat_feature, drop_first=True)
                processed_data = pd.concat([processed_data, dummies], axis=1)
                processed_data = processed_data.drop(cat_feature, axis=1)
        
        # Ensure all expected features are present
        for feat in feature_names:
            if feat not in processed_data.columns:
                processed_data[feat] = 0
        
        # Select only the features used during training
        processed_data = processed_data[feature_names]
        
        # Scale the data
        scaled_data = models['scaler'].transform(processed_data)
        
        # Make predictions
        predictions = {}
        probabilities = {}
        
        # Fitness level mapping
        fitness_levels = {0: "Poor", 1: "Average", 2: "Fit"}
        
        # Random Forest
        rf_pred = models['rf_model'].predict(scaled_data)[0]
        rf_prob = models['rf_model'].predict_proba(scaled_data)[0]
        predictions['Random Forest'] = fitness_levels[int(rf_pred)]
        probabilities['Random Forest'] = np.max(rf_prob)
        
        # Logistic Regression
        lr_pred = models['lr_model'].predict(scaled_data)[0]
        lr_prob = models['lr_model'].predict_proba(scaled_data)[0]
        predictions['Logistic Regression'] = fitness_levels[int(lr_pred)]
        probabilities['Logistic Regression'] = np.max(lr_prob)
        
        # Logistic Regression with SMOTE
        lr_smote_pred = models['lr_smote_model'].predict(scaled_data)[0]
        lr_smote_prob = models['lr_smote_model'].predict_proba(scaled_data)[0]
        predictions['LR (SMOTE)'] = fitness_levels[int(lr_smote_pred)]
        probabilities['LR (SMOTE)'] = np.max(lr_smote_prob)
        
        return predictions, probabilities
    
    except Exception as e:
        st.error(f"❌ Error during prediction: {str(e)}")
        return None, None

# Main App
st.title("💪 Fitness Level Predictor")
st.markdown("Using Machine Learning to predict your fitness level based on health indicators")

# Load models
models = load_models()

# Sidebar for model information
with st.sidebar:
    st.header("📊 Model Information")
    st.info("""
    **Trained Models:**
    - 🌲 Random Forest Classifier
    - 📈 Logistic Regression
    - ⚖️ Logistic Regression (SMOTE)
    
    **Fitness Levels:**
    - Poor (Class 0)
    - Average (Class 1)
    - Fit (Class 2)
    """)
    
    st.divider()
    
    st.header("⚙️ Settings")
    show_probabilities = st.checkbox("Show Model Confidence", value=True)
    show_comparison = st.checkbox("Compare All Models", value=True)

# Main content
tab1, tab2 = st.tabs(["🔮 Predictor", "📚 Guide"])

with tab1:
    st.header("Enter Your Health Indicators")
    
    # Create input columns
    col1, col2, col3 = st.columns(3)
    
    input_data_dict = {}
    
    with col1:
        st.subheader("Physical Metrics")
        input_data_dict['Age'] = st.number_input("Age (years)", min_value=15, max_value=100, value=30)
        input_data_dict['Heart_Rate'] = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=180, value=70)
        input_data_dict['Blood_Pressure_Systolic'] = st.number_input("Blood Pressure - Systolic (mmHg)", min_value=80, max_value=200, value=120)
    
    with col2:
        st.subheader("Health Indicators")
        input_data_dict['Blood_Pressure_Diastolic'] = st.number_input("Blood Pressure - Diastolic (mmHg)", min_value=40, max_value=120, value=80)
        input_data_dict['Cholesterol'] = st.number_input("Cholesterol Level (mg/dL)", min_value=100, max_value=300, value=200)
        input_data_dict['BMI'] = st.number_input("BMI", min_value=15.0, max_value=50.0, value=24.5, step=0.1)
    
    with col3:
        st.subheader("Lifestyle Factors")
        input_data_dict['Sleep_Hours'] = st.number_input("Sleep Hours per Night", min_value=0, max_value=12, value=7)
        input_data_dict['Exercise_Minutes'] = st.number_input("Weekly Exercise Minutes", min_value=0, max_value=600, value=150)
        input_data_dict['Stress_Level'] = st.slider("Stress Level (1-10)", 1, 10, 5)
    
    # Additional categorical features (if any exist)
    st.divider()
    st.subheader("Additional Information")
    
    col_cat1, col_cat2 = st.columns(2)
    with col_cat1:
        input_data_dict['Smoking'] = st.selectbox("Smoking Status", ["No", "Yes"])
        input_data_dict['Alcohol_Consumption'] = st.selectbox("Alcohol Consumption", ["None", "Moderate", "High"])
    
    with col_cat2:
        input_data_dict['Diet_Quality'] = st.selectbox("Diet Quality", ["Poor", "Fair", "Good", "Excellent"])
        input_data_dict['Hydration_Level'] = st.selectbox("Daily Hydration", ["Low", "Moderate", "High"])
    
    # Create DataFrame for prediction
    input_df = pd.DataFrame([input_data_dict])
    
    # Predict button
    if st.button("🚀 Predict Fitness Level", use_container_width=True, type="primary"):
        with st.spinner("Analyzing your health indicators..."):
            predictions, probabilities = predict_fitness_level(input_df, models)
            
            if predictions:
                # Get ensemble prediction (majority vote)
                pred_values = list(predictions.values())
                ensemble_pred = max(set(pred_values), key=pred_values.count)
                
                # Display main prediction
                st.markdown(f"""
                <div class="prediction-container">
                    <h2>Your Predicted Fitness Level</h2>
                    <h1 style="font-size: 48px; margin: 20px 0;">{str(ensemble_pred).upper()}</h1>
                    <p>Based on ensemble predictions from multiple ML models</p>
                </div>
                """, unsafe_allow_html=True)
                
                if show_probabilities:
                    st.subheader("📊 Model Predictions & Confidence")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    models_list = list(predictions.keys())
                    
                    with col1:
                        st.metric(
                            models_list[0],
                            predictions[models_list[0]],
                            delta=f"{get_confidence_color(probabilities[models_list[0]])} {probabilities[models_list[0]]:.1%}"
                        )
                    
                    with col2:
                        st.metric(
                            models_list[1],
                            predictions[models_list[1]],
                            delta=f"{get_confidence_color(probabilities[models_list[1]])} {probabilities[models_list[1]]:.1%}"
                        )
                    
                    with col3:
                        st.metric(
                            models_list[2],
                            predictions[models_list[2]],
                            delta=f"{get_confidence_color(probabilities[models_list[2]])} {probabilities[models_list[2]]:.1%}"
                        )
                
                if show_comparison:
                    st.divider()
                    st.subheader("🔍 Detailed Model Comparison")
                    
                    # Create visualization
                    comparison_data = {
                        'Model': list(predictions.keys()),
                        'Confidence': [probabilities[m] * 100 for m in predictions.keys()],
                        'Prediction': list(predictions.values())
                    }
                    
                    fig = go.Figure()
                    colors = {
                        'Random Forest': '#667eea',
                        'Logistic Regression': '#764ba2',
                        'LR (SMOTE)': '#f093fb'
                    }
                    
                    fig.add_trace(go.Bar(
                        x=comparison_data['Model'],
                        y=comparison_data['Confidence'],
                        marker_color=[colors[m] for m in comparison_data['Model']],
                        text=[f"{c:.1f}%<br>{p}" for c, p in zip(comparison_data['Confidence'], comparison_data['Prediction'])],
                        textposition="auto",
                    ))
                    
                    fig.update_layout(
                        title="Model Confidence Comparison",
                        xaxis_title="Model",
                        yaxis_title="Confidence (%)",
                        height=400,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations
                st.divider()
                st.subheader("💡 Health Recommendations")
                
                if str(ensemble_pred).lower() == "fit":
                    st.success("""
                    ✅ Great job! You're maintaining excellent fitness levels.
                    - Continue your current exercise routine
                    - Maintain a balanced diet and adequate sleep
                    - Regular health check-ups are recommended
                    """)
                elif str(ensemble_pred).lower() == "average":
                    st.warning("""
                    ⚠️ Your fitness level is average. Consider these improvements:
                    - Increase weekly exercise to at least 150 minutes
                    - Improve diet quality with more whole foods
                    - Aim for 7-8 hours of sleep per night
                    - Manage stress through meditation or yoga
                    """)
                else:
                    st.error("""
                    🚨 Your fitness level needs improvement:
                    - Start a structured exercise program
                    - Consult a healthcare provider
                    - Make dietary changes gradually
                    - Reduce stress and improve sleep habits
                    - Monitor vital signs regularly
                    """)

with tab2:
    st.header("📚 Guide & Information")
    
    st.subheader("How This Predictor Works")
    st.write("""
    This Fitness Level Predictor uses **three different machine learning models** to analyze your 
    health indicators and predict your current fitness level:
    
    1. **Random Forest Classifier** - Excellent for capturing complex patterns in health data
    2. **Logistic Regression** - A reliable baseline model for classification
    3. **Logistic Regression with SMOTE** - Handles class imbalance for better minority class prediction
    
    The ensemble approach combines all three models for more robust predictions.
    """)
    
    st.subheader("📊 Input Parameters Explained")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("""
        **Physical Metrics:**
        - **Age**: Your age in years
        - **Heart Rate**: Resting heart rate (lower is generally better)
        - **Blood Pressure**: Measured in mmHg (Systolic/Diastolic)
        
        **Health Indicators:**
        - **Cholesterol**: Total cholesterol level in mg/dL
        - **BMI**: Body Mass Index (weight/height²)
        """)
    
    with col2:
        st.write("""
        **Lifestyle Factors:**
        - **Sleep Hours**: Average hours of sleep per night
        - **Exercise Minutes**: Total minutes of exercise per week
        - **Stress Level**: Self-reported stress on a 1-10 scale
        
        **Additional Info:**
        - **Smoking**: Current smoking status
        - **Alcohol**: Consumption frequency
        - **Diet Quality**: Overall diet quality assessment
        """)
    
    st.divider()
    st.subheader("🎯 Fitness Level Definitions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **Poor**
        - Sedentary lifestyle
        - Poor cardiovascular fitness
        - Elevated health risks
        - Requires intervention
        """)
    
    with col2:
        st.warning("""
        **Average**
        - Moderate activity levels
        - Fair cardiovascular health
        - Room for improvement
        - Preventive measures needed
        """)
    
    with col3:
        st.success("""
        **Fit**
        - Regular exercise routine
        - Good cardiovascular health
        - Healthy lifestyle habits
        - Maintain current level
        """)
    
    st.divider()
    st.subheader("⚕️ Important Disclaimer")
    st.warning("""
    **This tool is for informational purposes only and should NOT be used as a substitute for 
    professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare 
    professionals before making significant health decisions.**
    """)
