"""
Diet Plan AI Model Training Script
Trains a machine learning model to recommend personalized diet plans
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json
import os

class DietPlanModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        
    def prepare_features(self, df):
        """Prepare features for model training"""
        print("[DATA] Preparing features...")
        
        # Create a copy to avoid modifying original
        data = df.copy()
        
        # Encode categorical variables
        categorical_cols = ['gender', 'activity_level', 'goal', 'dietary_preference']
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                data[f'{col}_encoded'] = self.label_encoders[col].fit_transform(data[col])
            else:
                data[f'{col}_encoded'] = self.label_encoders[col].transform(data[col])
        
        # Convert boolean to int
        data['has_diabetes_int'] = data['has_diabetes'].astype(int)
        
        # Select feature columns
        self.feature_columns = [
            'age', 'weight_kg', 'height_cm', 'bmi',
            'gender_encoded', 'activity_level_encoded', 
            'goal_encoded', 'dietary_preference_encoded',
            'has_diabetes_int', 'bmr', 'tdee', 'target_calories'
        ]
        
        X = data[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, data
    
    def create_meal_plan_labels(self, df):
        """Create labels from meal plans for classification"""
        print("[LABEL]  Creating meal plan labels...")
        
        # Extract meal plan characteristics
        labels = []
        
        for meal_plan_json in df['meal_plan']:
            meal_plan = json.loads(meal_plan_json)
            
            # Calculate total calories from meal plan
            total_calories = sum([meal['meal']['calories'] for meal in meal_plan])
            total_protein = sum([meal['meal']['protein'] for meal in meal_plan])
            total_carbs = sum([meal['meal']['carbs'] for meal in meal_plan])
            
            # Categorize meal plan type
            if total_calories < 1500:
                label = 'low_calorie_plan'
            elif total_calories > 2500:
                label = 'high_calorie_plan'
            elif total_protein > 100:
                label = 'high_protein_plan'
            elif total_carbs > 250:
                label = 'high_carb_plan'
            else:
                label = 'balanced_plan'
            
            labels.append(label)
        
        return np.array(labels)
    
    def train(self, X, y):
        """Train the model"""
        print("[AI] Training Random Forest model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nOK Model Training Complete!")
        print(f"[TARGET] Accuracy: {accuracy * 100:.2f}%")
        print(f"\n[DATA] Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n[INFO] Top 5 Most Important Features:")
        print(feature_importance.head())
        
        return accuracy
    
    def save_model(self, model_dir='models'):
        """Save trained model and encoders"""
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        
        # Save model
        joblib.dump(self.model, f'{model_dir}/diet_model.pkl')
        joblib.dump(self.scaler, f'{model_dir}/scaler.pkl')
        joblib.dump(self.label_encoders, f'{model_dir}/label_encoders.pkl')
        joblib.dump(self.feature_columns, f'{model_dir}/feature_columns.pkl')
        
        print(f"\n[SAVE] Model saved to {model_dir}/")
        print("   - diet_model.pkl")
        print("   - scaler.pkl")
        print("   - label_encoders.pkl")
        print("   - feature_columns.pkl")
    
    def load_model(self, model_dir='models'):
        """Load trained model and encoders"""
        self.model = joblib.load(f'{model_dir}/diet_model.pkl')
        self.scaler = joblib.load(f'{model_dir}/scaler.pkl')
        self.label_encoders = joblib.load(f'{model_dir}/label_encoders.pkl')
        self.feature_columns = joblib.load(f'{model_dir}/feature_columns.pkl')
        
        print(f"OK Model loaded from {model_dir}/")


def main():
    print("=" * 60)
    print("[DIET]  DIET PLAN AI MODEL TRAINING")
    print("=" * 60)
    print()
    
    # Check if training data exists
    if not os.path.exists('training_data2.csv'):
        print("[ERROR] Error: training_data2.csv not found!")
        print("[TIP] Please run sample_data.py first to generate training data.")
        return
    
    # Load training data
    print("[FILE] Loading training data...")
    df = pd.read_csv('training_data2.csv')
    print(f"OK Loaded {len(df)} samples")
    print()
    
    # Initialize model
    model = DietPlanModel()
    
    # Prepare features
    X, processed_df = model.prepare_features(df)
    
    # Create labels
    y = model.create_meal_plan_labels(df)
    
    print(f"[DATA] Label distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"   - {label}: {count} ({count/len(y)*100:.1f}%)")
    print()
    
    # Train model
    accuracy = model.train(X, y)
    
    # Save model
    model.save_model()
    
    print()
    print("=" * 60)
    print("OK TRAINING COMPLETE!")
    print(f"[TARGET] Final Model Accuracy: {accuracy * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
