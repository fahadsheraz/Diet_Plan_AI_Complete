"""
Diet Plan Recommendation Engine
Uses trained ML model to generate personalized diet plans
"""

import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime, timedelta

class DietRecommender:
    def __init__(self, model_dir='models'):
        """Initialize the recommender with trained model"""
        try:
            self.model = joblib.load(f'{model_dir}/diet_model.pkl')
            self.scaler = joblib.load(f'{model_dir}/scaler.pkl')
            self.label_encoders = joblib.load(f'{model_dir}/label_encoders.pkl')
            self.feature_columns = joblib.load(f'{model_dir}/feature_columns.pkl')
            print("OK Model loaded successfully!")
        except Exception as e:
            print(f"ERROR Error loading model: {e}")
            raise
        
        # Meal database
        self.meals = {
            'keto': [
                {'name': 'Grilled Salmon with Asparagus (Keto)', 'calories': 450, 'protein': 35, 'carbs': 5, 'fat': 32},
                {'name': 'Beef Steak with Butter', 'calories': 550, 'protein': 45, 'carbs': 2, 'fat': 40},
                {'name': 'Scrambled Eggs with Avocado', 'calories': 380, 'protein': 18, 'carbs': 4, 'fat': 30},
                {'name': 'Chicken Salad with Olive Oil', 'calories': 400, 'protein': 30, 'carbs': 6, 'fat': 28},
            ],
            'mediterranean': [
                {'name': 'Greek Salad with Feta', 'calories': 320, 'protein': 12, 'carbs': 15, 'fat': 22},
                {'name': 'Grilled Fish with Lemon & Herbs', 'calories': 350, 'protein': 35, 'carbs': 10, 'fat': 18},
                {'name': 'Hummus with Veggies & Whole Wheat Pita', 'calories': 380, 'protein': 14, 'carbs': 45, 'fat': 16},
                {'name': 'Lentil Soup', 'calories': 300, 'protein': 18, 'carbs': 35, 'fat': 10},
            ],
            'high_protein_low_carb': [
                {'name': 'Grilled Chicken Breast with Vegetables', 'calories': 350, 'protein': 45, 'carbs': 15, 'fat': 12},
                {'name': 'Fish Tikka with Salad', 'calories': 320, 'protein': 40, 'carbs': 10, 'fat': 14},
                {'name': 'Egg White Omelette with Spinach', 'calories': 180, 'protein': 25, 'carbs': 8, 'fat': 6},
                {'name': 'Grilled Beef Kebabs', 'calories': 380, 'protein': 42, 'carbs': 12, 'fat': 18},
                {'name': 'Tuna Salad', 'calories': 280, 'protein': 38, 'carbs': 12, 'fat': 10},
            ],
            'balanced': [
                {'name': 'Chicken Biryani (Small)', 'calories': 450, 'protein': 30, 'carbs': 55, 'fat': 12},
                {'name': 'Daal Chawal with Vegetables', 'calories': 400, 'protein': 18, 'carbs': 65, 'fat': 8},
                {'name': 'Roti with Chicken Curry', 'calories': 420, 'protein': 32, 'carbs': 48, 'fat': 14},
                {'name': 'Rice with Fish Curry', 'calories': 410, 'protein': 28, 'carbs': 52, 'fat': 12},
                {'name': 'Chicken Karahi with Naan', 'calories': 480, 'protein': 35, 'carbs': 50, 'fat': 16},
            ],
            'high_carb_moderate_protein': [
                {'name': 'Pasta with Chicken', 'calories': 520, 'protein': 28, 'carbs': 72, 'fat': 14},
                {'name': 'Rice with Daal and Vegetables', 'calories': 480, 'protein': 20, 'carbs': 78, 'fat': 10},
                {'name': 'Whole Wheat Paratha with Yogurt', 'calories': 380, 'protein': 15, 'carbs': 58, 'fat': 12},
                {'name': 'Oatmeal with Fruits and Nuts', 'calories': 350, 'protein': 12, 'carbs': 62, 'fat': 8},
            ],
            'low_calorie': [
                {'name': 'Vegetable Salad with Grilled Chicken', 'calories': 250, 'protein': 28, 'carbs': 18, 'fat': 8},
                {'name': 'Vegetable Soup', 'calories': 180, 'protein': 8, 'carbs': 25, 'fat': 5},
                {'name': 'Grilled Fish with Steamed Vegetables', 'calories': 280, 'protein': 32, 'carbs': 15, 'fat': 10},
                {'name': 'Fruit Salad with Yogurt', 'calories': 200, 'protein': 8, 'carbs': 35, 'fat': 4},
                {'name': 'Chicken Soup with Vegetables', 'calories': 220, 'protein': 22, 'carbs': 20, 'fat': 6},
            ],
            'high_calorie': [
                {'name': 'Chicken Biryani (Large)', 'calories': 750, 'protein': 42, 'carbs': 88, 'fat': 24},
                {'name': 'Beef Nihari with Naan', 'calories': 820, 'protein': 48, 'carbs': 72, 'fat': 35},
                {'name': 'Mutton Karahi with Rice', 'calories': 780, 'protein': 45, 'carbs': 68, 'fat': 38},
                {'name': 'Pasta with Cream Sauce', 'calories': 680, 'protein': 25, 'carbs': 82, 'fat': 28},
                {'name': 'Chicken Tikka Masala with Rice', 'calories': 720, 'protein': 40, 'carbs': 75, 'fat': 26},
            ],
            'vegetarian': [
                {'name': 'Daal with Rice and Vegetables', 'calories': 420, 'protein': 18, 'carbs': 68, 'fat': 9},
                {'name': 'Paneer Tikka with Roti', 'calories': 380, 'protein': 22, 'carbs': 42, 'fat': 14},
                {'name': 'Vegetable Biryani', 'calories': 450, 'protein': 12, 'carbs': 72, 'fat': 12},
                {'name': 'Chana Masala with Rice', 'calories': 410, 'protein': 16, 'carbs': 65, 'fat': 10},
                {'name': 'Palak Paneer', 'calories': 390, 'protein': 20, 'carbs': 15, 'fat': 25},
            ],
            'paleo': [
                {'name': 'Grilled Chicken & Sweet Potato', 'calories': 450, 'protein': 40, 'carbs': 35, 'fat': 12},
                {'name': 'Beef Stir Fry with Veggies', 'calories': 480, 'protein': 42, 'carbs': 20, 'fat': 22},
                {'name': 'Baked Salmon with Broccoli', 'calories': 420, 'protein': 38, 'carbs': 12, 'fat': 20},
                {'name': 'Fruit & Nut Mix Bowl', 'calories': 350, 'protein': 10, 'carbs': 40, 'fat': 18},
            ],
            'diabetic_friendly': [
                {'name': 'Grilled Chicken with Brown Rice', 'calories': 380, 'protein': 35, 'carbs': 38, 'fat': 10},
                {'name': 'Fish with Quinoa and Vegetables', 'calories': 350, 'protein': 32, 'carbs': 35, 'fat': 11},
                {'name': 'Daal with Vegetables (No Rice)', 'calories': 280, 'protein': 18, 'carbs': 32, 'fat': 8},
                {'name': 'Egg Curry with Cauliflower Rice', 'calories': 320, 'protein': 24, 'carbs': 22, 'fat': 16},
                {'name': 'Grilled Fish with Salad', 'calories': 300, 'protein': 36, 'carbs': 18, 'fat': 12},
            ]
        }
        
        self.snacks = [
            {'name': 'Apple with Almonds', 'calories': 150, 'protein': 4, 'carbs': 20, 'fat': 7},
            {'name': 'Greek Yogurt', 'calories': 120, 'protein': 15, 'carbs': 10, 'fat': 3},
            {'name': 'Protein Shake', 'calories': 180, 'protein': 25, 'carbs': 12, 'fat': 4},
            {'name': 'Mixed Nuts (30g)', 'calories': 200, 'protein': 6, 'carbs': 8, 'fat': 16},
            {'name': 'Banana with Peanut Butter', 'calories': 220, 'protein': 7, 'carbs': 28, 'fat': 10},
            {'name': 'Boiled Eggs (2)', 'calories': 140, 'protein': 12, 'carbs': 2, 'fat': 10},
            {'name': 'Fruit Smoothie', 'calories': 180, 'protein': 6, 'carbs': 32, 'fat': 4},
            {'name': 'Keto Fat Bomb (Coconut)', 'calories': 180, 'protein': 2, 'carbs': 2, 'fat': 18},
            {'name': 'Carrot Sticks with Hummus', 'calories': 140, 'protein': 4, 'carbs': 18, 'fat': 7},
        ]
    
    def calculate_bmr(self, weight, height, age, gender):
        """Calculate Basal Metabolic Rate"""
        if gender.lower() == 'male':
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161
        return bmr
    
    def calculate_tdee(self, bmr, activity_level):
        """Calculate Total Daily Energy Expenditure"""
        activity_multipliers = {
            'sedentary': 1.2,
            'lightly_active': 1.375,
            'moderately_active': 1.55,
            'very_active': 1.725,
            'extremely_active': 1.9
        }
        return bmr * activity_multipliers.get(activity_level.lower(), 1.2)
    
    def calculate_target_calories(self, tdee, goal):
        """Calculate target calories based on goal"""
        goal = goal.lower()
        if goal == 'weight_loss':
            return tdee - 500
        elif goal in ['weight_gain', 'muscle_gain']:
            return tdee + 300
        elif goal in ['maintain_weight', 'improve_energy', 'general_health', 'heart_health', 'better_sleep', 'blood_sugar_control']:
            return tdee
        else:
            return tdee
    
    def prepare_user_features(self, user_profile):
        """Prepare user features for prediction"""
        user_profile['goal'] = user_profile['goal'].lower()
        
        # Calculate metrics
        bmi = user_profile['weight_kg'] / ((user_profile['height_cm']/100) ** 2)
        bmr = self.calculate_bmr(
            user_profile['weight_kg'],
            user_profile['height_cm'],
            user_profile['age'],
            user_profile['gender']
        )
        tdee = self.calculate_tdee(bmr, user_profile['activity_level'])
        target_calories = self.calculate_target_calories(tdee, user_profile['goal'])
        
        # Create feature dictionary
        features = {
            'age': user_profile['age'],
            'weight_kg': user_profile['weight_kg'],
            'height_cm': user_profile['height_cm'],
            'bmi': bmi,
            'gender_encoded': self.label_encoders['gender'].transform([user_profile['gender']])[0],
            'activity_level_encoded': self.label_encoders['activity_level'].transform([user_profile['activity_level']])[0],
            'goal_encoded': self.label_encoders['goal'].transform([user_profile['goal']])[0],
            'dietary_preference_encoded': self.label_encoders['dietary_preference'].transform([user_profile['dietary_preference']])[0],
            'has_diabetes_int': int(user_profile.get('has_diabetes', False)),
            'bmr': bmr,
            'tdee': tdee,
            'target_calories': target_calories
        }
        
        # Create DataFrame with correct column order
        X = pd.DataFrame([features])[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return X_scaled, target_calories, bmi, bmr, tdee
    
    def generate_meal_plan(self, user_profile, num_days=7):
        """Generate personalized meal plan for multiple days"""
        # Prepare features and predict
        X_scaled, target_calories, bmi, bmr, tdee = self.prepare_user_features(user_profile)
        plan_type = self.model.predict(X_scaled)[0]
        
        # Determine meal category
        goal = user_profile.get('goal', '').lower()
        diet_pref = user_profile['dietary_preference']
        has_diabetes = user_profile.get('has_diabetes', False)
        
        # Logic to select meal category based on extensive preferences
        if diet_pref == 'keto':
            primary_category = 'keto'
        elif diet_pref == 'paleo':
            primary_category = 'paleo'
        elif diet_pref == 'mediterranean':
            primary_category = 'mediterranean'
        elif has_diabetes or goal == 'blood_sugar_control' or diet_pref == 'low_carb':
            primary_category = 'diabetic_friendly'
        elif diet_pref in ['vegetarian', 'vegan']:
            primary_category = 'vegetarian'
        elif goal == 'weight_loss':
            primary_category = 'low_calorie'
        elif goal in ['weight_gain', 'muscle_gain']:
            primary_category = 'high_calorie'
        elif goal == 'heart_health':
            primary_category = 'balanced'
        elif plan_type == 'low_calorie_plan':
            primary_category = 'low_calorie'
        elif plan_type == 'high_calorie_plan':
            primary_category = 'high_calorie'
        elif plan_type == 'high_protein_plan':
            primary_category = 'high_protein_low_carb'
        elif plan_type == 'high_carb_plan':
            primary_category = 'high_carb_moderate_protein'
        else:
            primary_category = 'balanced'
        
        # Generate daily plans
        weekly_plan = []
        available_meals = self.meals.get(primary_category, self.meals['balanced'])
        
        for day in range(num_days):
            daily_meals = []
            
            # Breakfast
            breakfast = np.random.choice(available_meals)
            daily_meals.append({
                'meal_type': 'Breakfast',
                'time': '08:00 AM',
                'food': breakfast
            })
            
            # Morning Snack
            snack1 = np.random.choice(self.snacks)
            daily_meals.append({
                'meal_type': 'Morning Snack',
                'time': '11:00 AM',
                'food': snack1
            })
            
            # Lunch
            lunch = np.random.choice(available_meals)
            daily_meals.append({
                'meal_type': 'Lunch',
                'time': '01:00 PM',
                'food': lunch
            })
            
            # Evening Snack
            snack2 = np.random.choice(self.snacks)
            daily_meals.append({
                'meal_type': 'Evening Snack',
                'time': '05:00 PM',
                'food': snack2
            })
            
            # Dinner
            dinner = np.random.choice(available_meals)
            daily_meals.append({
                'meal_type': 'Dinner',
                'time': '08:00 PM',
                'food': dinner
            })
            
            # Calculate daily totals
            total_calories = sum([meal['food']['calories'] for meal in daily_meals])
            total_protein = sum([meal['food']['protein'] for meal in daily_meals])
            total_carbs = sum([meal['food']['carbs'] for meal in daily_meals])
            total_fat = sum([meal['food']['fat'] for meal in daily_meals])
            
            weekly_plan.append({
                'day': day + 1,
                'date': (datetime.now() + timedelta(days=day)).strftime('%Y-%m-%d'),
                'meals': daily_meals,
                'daily_totals': {
                    'calories': round(total_calories, 2),
                    'protein': round(total_protein, 2),
                    'carbs': round(total_carbs, 2),
                    'fat': round(total_fat, 2)
                }
            })
        
        return {
            'user_profile': user_profile,
            'health_metrics': {
                'bmi': round(bmi, 2),
                'bmr': round(bmr, 2),
                'tdee': round(tdee, 2),
                'target_calories': round(target_calories, 2)
            },
            'recommended_plan_type': plan_type,
            'meal_category': primary_category,
            'weekly_plan': weekly_plan
        }
    
    def print_meal_plan(self, recommendation):
        """Print meal plan in a readable format"""
        print("\n" + "="*80)
        print("[DIET]  PERSONALIZED DIET PLAN RECOMMENDATION")
        print("="*80)
        
        # User Profile
        profile = recommendation['user_profile']
        print(f"\n[USER] User Profile:")
        print(f"   Age: {profile['age']} years")
        print(f"   Gender: {profile['gender'].title()}")
        print(f"   Weight: {profile['weight_kg']} kg")
        print(f"   Height: {profile['height_cm']} cm")
        print(f"   Activity Level: {profile['activity_level'].replace('_', ' ').title()}")
        print(f"   Goal: {profile['goal'].replace('_', ' ').title()}")
        print(f"   Dietary Preference: {profile['dietary_preference'].replace('_', ' ').title()}")
        print(f"   Diabetes: {'Yes' if profile.get('has_diabetes', False) else 'No'}")
        
        # Health Metrics
        metrics = recommendation['health_metrics']
        print(f"\n[DATA] Health Metrics:")
        print(f"   BMI: {metrics['bmi']}")
        print(f"   BMR: {metrics['bmr']} calories/day")
        print(f"   TDEE: {metrics['tdee']} calories/day")
        print(f"   Target Calories: {metrics['target_calories']} calories/day")
        
        # Recommendation
        print(f"\n[TARGET] Recommended Plan Type: {recommendation['recommended_plan_type'].replace('_', ' ').title()}")
        print(f"[MEAL] Meal Category: {recommendation['meal_category'].replace('_', ' ').title()}")
        
        # Weekly Plan
        print(f"\n[CALENDAR] 7-DAY MEAL PLAN:")
        print("="*80)
        
        for day_plan in recommendation['weekly_plan']:
            print(f"\n[DAY] Day {day_plan['day']} - {day_plan['date']}")
            print("-"*80)
            
            for meal in day_plan['meals']:
                food = meal['food']
                print(f"\n   {meal['meal_type']} ({meal['time']}):")
                print(f"   [DIET]  {food['name']}")
                print(f"   [DATA] Calories: {food['calories']} | Protein: {food['protein']}g | Carbs: {food['carbs']}g | Fat: {food['fat']}g")
            
            totals = day_plan['daily_totals']
            print(f"\n   OK Daily Totals:")
            print(f"   [DATA] Calories: {totals['calories']} | Protein: {totals['protein']}g | Carbs: {totals['carbs']}g | Fat: {totals['fat']}g")
            print("-"*80)
        
        print("\n" + "="*80)
        print("OK Meal plan generated successfully!")
        print("="*80 + "\n")


if __name__ == "__main__":
    # Example usage
    recommender = DietRecommender()
    
    # Example user profile
    user = {
        'age': 30,
        'gender': 'male',
        'weight_kg': 75,
        'height_cm': 175,
        'activity_level': 'moderately_active',
        'goal': 'muscle_gain',
        'dietary_preference': 'none',
        'has_diabetes': False
    }
    
    recommendation = recommender.generate_meal_plan(user, num_days=7)
    recommender.print_meal_plan(recommendation)
