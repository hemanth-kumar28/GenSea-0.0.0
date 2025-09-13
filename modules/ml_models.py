import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

class MLPredictor:
    def __init__(self):
        self.fish_abundance_model = None
        self.hotspot_classifier = None
        self.scaler = None
        self.feature_columns = None
        self.fish_model_score = None
        self.hotspot_model_score = None
    
    def train_models(self, data):
        """Train both the fish abundance and hotspot classification models"""
        try:
            # Prepare features and targets
            self._prepare_features(data)
            
            # Train fish abundance model
            self._train_fish_abundance_model(data)
            
            # Train hotspot classification model
            self._train_hotspot_model(data)
            
        except Exception as e:
            raise Exception(f"Error training models: {str(e)}")
    
    def _prepare_features(self, data):
        """Prepare feature columns for modeling"""
        # Select relevant features for prediction
        self.feature_columns = [
            'temperature', 'salinity', 'oxygen', 
            'biodiversity_index', 'species_detected'
        ]
        
        # Initialize scaler
        self.scaler = StandardScaler()
    
    def _train_fish_abundance_model(self, data):
        """Train Random Forest model to predict fish abundance"""
        # Prepare features and target
        X = data[self.feature_columns]
        y = data['fish_count']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.fish_abundance_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        self.fish_abundance_model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.fish_abundance_model.predict(X_test_scaled)
        self.fish_model_score = r2_score(y_test, y_pred)
        
        print(f"Fish Abundance Model R² Score: {self.fish_model_score:.3f}")
    
    def _train_hotspot_model(self, data):
        """Train Logistic Regression model to classify biodiversity hotspots"""
        # Prepare features and target
        X = data[self.feature_columns]
        y = data['is_hotspot']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features (use the same scaler)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.hotspot_classifier = LogisticRegression(
            random_state=42,
            max_iter=1000
        )
        
        self.hotspot_classifier.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.hotspot_classifier.predict(X_test_scaled)
        self.hotspot_model_score = accuracy_score(y_test, y_pred)
        
        print(f"Hotspot Classification Accuracy: {self.hotspot_model_score:.3f}")
    
    def predict_fish_abundance(self, temperature, salinity, oxygen, biodiversity_index, species_detected):
        """Predict fish abundance for given conditions"""
        if self.fish_abundance_model is None:
            raise ValueError("Fish abundance model not trained")
        
        # Prepare input data
        input_data = np.array([[temperature, salinity, oxygen, biodiversity_index, species_detected]])
        
        # Scale input
        input_scaled = self.scaler.transform(input_data)
        
        # Make prediction
        prediction = self.fish_abundance_model.predict(input_scaled)[0]
        
        return max(0, prediction)  # Ensure non-negative prediction
    
    def predict_hotspot(self, temperature, salinity, oxygen, biodiversity_index, species_detected):
        """Predict if location is a biodiversity hotspot"""
        if self.hotspot_classifier is None:
            raise ValueError("Hotspot classification model not trained")
        
        # Prepare input data
        input_data = np.array([[temperature, salinity, oxygen, biodiversity_index, species_detected]])
        
        # Scale input
        input_scaled = self.scaler.transform(input_data)
        
        # Make prediction
        prediction = self.hotspot_classifier.predict(input_scaled)[0]
        
        return bool(prediction)
    
    def get_feature_importance(self):
        """Get feature importance from the Random Forest model"""
        if self.fish_abundance_model is None:
            return None
        
        importance = self.fish_abundance_model.feature_importances_
        feature_importance = dict(zip(self.feature_columns, importance))
        
        return feature_importance
    
    def predict_batch(self, data):
        """Make batch predictions for multiple samples"""
        if self.fish_abundance_model is None or self.hotspot_classifier is None:
            raise ValueError("Models not trained")
        
        # Prepare features
        X = data[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        fish_predictions = self.fish_abundance_model.predict(X_scaled)
        hotspot_predictions = self.hotspot_classifier.predict(X_scaled)
        
        # Create results dataframe
        results = data.copy()
        results['predicted_fish_count'] = fish_predictions
        results['predicted_hotspot'] = hotspot_predictions
        
        return results
    
    def save_models(self, filepath_prefix):
        """Save trained models to disk"""
        if self.fish_abundance_model is not None:
            joblib.dump(self.fish_abundance_model, f"{filepath_prefix}_fish_model.pkl")
        
        if self.hotspot_classifier is not None:
            joblib.dump(self.hotspot_classifier, f"{filepath_prefix}_hotspot_model.pkl")
        
        if self.scaler is not None:
            joblib.dump(self.scaler, f"{filepath_prefix}_scaler.pkl")
    
    def load_models(self, filepath_prefix):
        """Load trained models from disk"""
        try:
            self.fish_abundance_model = joblib.load(f"{filepath_prefix}_fish_model.pkl")
            self.hotspot_classifier = joblib.load(f"{filepath_prefix}_hotspot_model.pkl")
            self.scaler = joblib.load(f"{filepath_prefix}_scaler.pkl")
        except FileNotFoundError:
            raise Exception("Model files not found. Please train models first.")
