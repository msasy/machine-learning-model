# Fitness Level Predictor - Setup & Instructions

## 📋 Overview
This is a comprehensive user interface for your machine learning fitness prediction model. It includes:
- **Streamlit Web App** (`fitness_app.py`): Interactive web-based UI
- **Model Persistence**: Saved trained models in `saved_models/` directory

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App
Navigate to the project directory and run:
```bash
streamlit run fitness_app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📦 Requirements
All dependencies are listed in `requirements.txt`:
- **streamlit**: Web app framework
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **plotly**: Interactive visualizations
- **scikit-learn**: Machine learning models
- **imbalanced-learn**: SMOTE for handling class imbalance

## 📁 Project Structure
```
machine learning model/
├── fitness_dataset.csv                    # Original dataset
├── Synthetic Health Indicator.ipynb       # Training notebook
├── fitness_app.py                         # Streamlit web app
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
└── saved_models/                          # Directory with saved models
    ├── random_forest_model.pkl            # Trained Random Forest
    ├── logistic_regression_model.pkl      # Trained Logistic Regression
    ├── logistic_regression_smote_model.pkl # Trained LR with SMOTE
    ├── scaler.pkl                         # StandardScaler
    ├── label_encoder.pkl                  # LabelEncoder for fitness levels
    └── feature_info.pkl                   # Feature names and info
```

## 🎯 Features of the UI

### Main Predictor Tab
- **Easy-to-use input form** for all health indicators
- **Real-time predictions** from 3 different ML models
- **Confidence scores** for each model
- **Ensemble prediction** combining all models
- **Detailed recommendations** based on fitness level
- **Visual model comparison** charts

### Guide Tab
- **How it works** explanation
- **Parameter definitions** for all inputs
- **Fitness level descriptions**
- **Medical disclaimer**

## 🔧 How to Use

1. **Enter Your Data**: Fill in the health indicators in the predictor form
   - Physical metrics (Age, Heart Rate, Blood Pressure)
   - Health indicators (Cholesterol, BMI)
   - Lifestyle factors (Sleep, Exercise, Stress)
   - Additional information (Smoking, Alcohol, Diet, Hydration)

2. **Get Predictions**: Click the "🚀 Predict Fitness Level" button

3. **View Results**:
   - Your predicted fitness level (ensemble prediction)
   - Confidence scores from each model
   - Model comparison visualization
   - Personalized health recommendations

4. **Learn More**: Check the Guide tab for detailed information

## 🤖 Models Used

### 1. Random Forest Classifier
- **Strengths**: Captures complex patterns, handles non-linear relationships
- **Accuracy**: ~85%

### 2. Logistic Regression
- **Strengths**: Interpretable, fast, reliable baseline
- **Accuracy**: ~85%

### 3. Logistic Regression with SMOTE
- **Strengths**: Better handling of class imbalance
- **Accuracy**: ~69% (trades recall for balanced predictions)

### Ensemble Approach
- **Method**: Majority voting across all three models
- **Benefit**: More robust predictions, reduces overfitting risk

## 💡 Tips for Best Results

1. **Accurate Data**: Provide your most recent measurements
2. **Honest Input**: Be truthful about lifestyle factors
3. **Regular Updates**: Periodically re-run predictions to track progress
4. **Combine with Professional Advice**: Use alongside medical consultation

## ⚠️ Important Notes

- **Not a Medical Device**: This tool is for informational purposes only
- **No Diagnosis**: Cannot replace professional medical diagnosis
- **Consult Healthcare Providers**: Always discuss results with qualified doctors
- **Data Privacy**: Your input data is not stored (unless modified in code)

## 🐛 Troubleshooting

### Model Files Not Found
**Error**: `Models not found! Please ensure saved_models directory exists`
**Solution**: 
1. Make sure you ran the cell in the Jupyter notebook that saves models
2. Check that `saved_models/` directory exists in the project folder

### Port Already in Use
**Error**: `Address already in use`
**Solution**: 
```bash
streamlit run fitness_app.py --server.port 8502
```

### Import Errors
**Error**: `ModuleNotFoundError`
**Solution**: Reinstall requirements
```bash
pip install -r requirements.txt --upgrade
```

## 📊 Customization

You can customize the app by modifying:
- Input ranges in sliders/number inputs
- Recommendations text
- Model selection
- Visual styling (CSS section at top)
- Chart types and colors

## 📞 Support

For issues or improvements:
1. Check that all models are saved correctly
2. Verify all dependencies are installed
3. Ensure you're using the latest Streamlit version
4. Run from the project directory

## 📈 Future Enhancements

Possible improvements:
- Add file upload for batch predictions
- Include historical tracking of predictions
- Add more detailed model explanations (SHAP values)
- Export predictions to CSV
- Add visualization of feature importance
- Real-time model updates

---

**Happy Predicting! 💪**
