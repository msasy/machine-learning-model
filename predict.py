"""
Fitness Level Predictor - Programmatic Interface
Use this script to make predictions programmatically without the Streamlit UI
Example: python predict.py
"""

import pickle
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder

class FitnessPredictor:
    """Interface for making fitness level predictions"""
    
    def __init__(self, models_dir='saved_models'):
        """Load all models and preprocessing objects"""
        self.models_dir = models_dir
        self._load_models()
    
    def _load_models(self):
        """Load saved models and preprocessing objects"""
        try:
            with open(os.path.join(self.models_dir, 'random_forest_model.pkl'), 'rb') as f:
                self.rf_model = pickle.load(f)
            
            with open(os.path.join(self.models_dir, 'logistic_regression_model.pkl'), 'rb') as f:
                self.lr_model = pickle.load(f)
            
            with open(os.path.join(self.models_dir, 'logistic_regression_smote_model.pkl'), 'rb') as f:
                self.lr_smote_model = pickle.load(f)
            
            with open(os.path.join(self.models_dir, 'scaler.pkl'), 'rb') as f:
                self.scaler = pickle.load(f)
            
            with open(os.path.join(self.models_dir, 'label_encoder.pkl'), 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            with open(os.path.join(self.models_dir, 'feature_info.pkl'), 'rb') as f:
                self.feature_info = pickle.load(f)
            
            print("✅ All models loaded successfully!")
        
        except FileNotFoundError as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def predict(self, input_dict):
        """
        Make predictions based on input dictionary
        
        Args:
            input_dict: Dictionary with feature names as keys and values
            
        Returns:
            Dictionary with predictions and probabilities
        """
        try:
            # Create DataFrame
            input_df = pd.DataFrame([input_dict])
            
            # Prepare data
            processed_data = input_df.copy()
            categorical_features = self.feature_info['categorical_features']
            
            # Handle categorical features
            for cat_feature in categorical_features:
                if cat_feature in processed_data.columns:
                    dummies = pd.get_dummies(processed_data[cat_feature], 
                                           prefix=cat_feature, drop_first=True)
                    processed_data = pd.concat([processed_data, dummies], axis=1)
                    processed_data = processed_data.drop(cat_feature, axis=1)
            
            # Ensure all features are present
            feature_names = self.feature_info['feature_names']
            for feat in feature_names:
                if feat not in processed_data.columns:
                    processed_data[feat] = 0
            
            # Select correct features
            processed_data = processed_data[feature_names]
            
            # Scale data
            scaled_data = self.scaler.transform(processed_data)
            
            # Make predictions
            results = {
                'Random Forest': {
                    'prediction': self.label_encoder.inverse_transform(
                        [self.rf_model.predict(scaled_data)[0]])[0],
                    'confidence': np.max(self.rf_model.predict_proba(scaled_data))
                },
                'Logistic Regression': {
                    'prediction': self.label_encoder.inverse_transform(
                        [self.lr_model.predict(scaled_data)[0]])[0],
                    'confidence': np.max(self.lr_model.predict_proba(scaled_data))
                },
                'LR (SMOTE)': {
                    'prediction': self.label_encoder.inverse_transform(
                        [self.lr_smote_model.predict(scaled_data)[0]])[0],
                    'confidence': np.max(self.lr_smote_model.predict_proba(scaled_data))
                }
            }
            
            # Ensemble prediction (majority vote)
            predictions = [v['prediction'] for v in results.values()]
            ensemble_pred = max(set(predictions), key=predictions.count)
            
            return {
                'ensemble_prediction': ensemble_pred,
                'model_predictions': results,
                'input_data': input_dict
            }
        
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            raise
    
    def predict_batch(self, input_df):
        """
        Make predictions for multiple samples
        
        Args:
            input_df: DataFrame with samples to predict
            
        Returns:
            List of prediction results
        """
        results = []
        for idx, row in input_df.iterrows():
            result = self.predict(row.to_dict())
            result['sample_index'] = idx
            results.append(result)
        return results
    
    def get_feature_names(self):
        """Get list of expected feature names"""
        return self.feature_info['feature_names']
    
    def get_fitness_levels(self):
        """Get list of possible fitness levels"""
        return self.label_encoder.classes_.tolist()

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = FitnessPredictor()
    
    # Example input
    sample_input = {
        'Age': 35,
        'Heart_Rate': 65,
        'Blood_Pressure_Systolic': 120,
        'Blood_Pressure_Diastolic': 80,
        'Cholesterol': 190,
        'BMI': 23.5,
        'Sleep_Hours': 7,
        'Exercise_Minutes': 150,
        'Stress_Level': 5,
        'Smoking': 'No',
        'Alcohol_Consumption': 'Moderate',
        'Diet_Quality': 'Good',
        'Hydration_Level': 'High'
    }
    
    print("\n" + "="*60)
    print("FITNESS LEVEL PREDICTION")
    print("="*60)
    
    print("\n📊 Input Data:")
    print("-" * 60)
    for key, value in sample_input.items():
        print(f"  {key}: {value}")
    
    # Make prediction
    print("\n🔮 Making predictions...")
    print("-" * 60)
    result = predictor.predict(sample_input)
    
    # Display results
    print("\n✅ RESULTS:")
    print("-" * 60)
    print(f"\n🎯 Ensemble Prediction: {result['ensemble_prediction'].upper()}")
    print("\n📈 Individual Model Predictions:")
    
    for model_name, pred_info in result['model_predictions'].items():
        confidence = pred_info['confidence'] * 100
        prediction = pred_info['prediction']
        print(f"  • {model_name}:")
        print(f"    - Prediction: {prediction}")
        print(f"    - Confidence: {confidence:.2f}%")
    
    print("\n" + "="*60)
    
    # Example: Batch prediction
    print("\n💡 TIP: Use predict_batch() for multiple inputs:")
    print("  results = predictor.predict_batch(df)")
    
    print("\n📋 Available fitness levels:")
    print(f"  {', '.join(predictor.get_fitness_levels())}")
    
    print("\n" + "="*60 + "\n")
