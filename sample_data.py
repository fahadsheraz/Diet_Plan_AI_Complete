"""
Sample Data Generator for Diet Plan ML Model
Generates realistic training data based on health profiles
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

class DietDataGenerator:
    def __init__(self):
        self.activity_levels = ['sedentary', 'lightly_active', 'moderately_active', 'very_active', 'extremely_active']
        
        # Updated Goals from user images
        self.goals = [
            'weight_loss', 'weight_gain', 'muscle_gain', 'maintain_weight',
            'blood_sugar_control', 'improve_energy', 'better_sleep', 
            'general_health', 'heart_health'
        ]
        
        # Updated Preferences from user images
        self.dietary_preferences = [
            'balanced_diet', 'vegetarian', 'vegan', 'keto', 'paleo',
            'gluten_free', 'dairy_free', 'low_carb', 'mediterranean'
        ]
        
        # Meal database categorized by nutritional profile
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
            ],
            'balanced': [
                {'name': 'Chicken Biryani (Small)', 'calories': 450, 'protein': 30, 'carbs': 55, 'fat': 12},
                {'name': 'Daal Chawal with Vegetables', 'calories': 400, 'protein': 18, 'carbs': 65, 'fat': 8},
                {'name': 'Roti with Chicken Curry', 'calories': 420, 'protein': 32, 'carbs': 48, 'fat': 14},
                {'name': 'Rice with Fish Curry', 'calories': 410, 'protein': 28, 'carbs': 52, 'fat': 12},
            ],
            'high_carb_moderate_protein': [
                {'name': 'Pasta with Chicken', 'calories': 520, 'protein': 28, 'carbs': 72, 'fat': 14},
                {'name': 'Rice with Daal and Vegetables', 'calories': 480, 'protein': 20, 'carbs': 78, 'fat': 10},
                {'name': 'Whole Wheat Paratha with Yogurt', 'calories': 380, 'protein': 15, 'carbs': 58, 'fat': 12},
                {'name': 'Oatmeal with Fruits and Nuts', 'calories': 350, 'protein': 12, 'carbs': 62, 'fat': 8},
            ],
            'low_calorie': [
                {'name': 'Vegetable Salad with Grilled Chicken', 'calories': 250, 'protein': 28, 'carbs': 18, 'fat': 8},
                {'name': 'Soup with Vegetables', 'calories': 180, 'protein': 8, 'carbs': 25, 'fat': 5},
                {'name': 'Grilled Fish with Steamed Vegetables', 'calories': 280, 'protein': 32, 'carbs': 15, 'fat': 10},
                {'name': 'Fruit Salad with Yogurt', 'calories': 200, 'protein': 8, 'carbs': 35, 'fat': 4},
            ],
            'high_calorie': [
                {'name': 'Chicken Biryani (Large)', 'calories': 750, 'protein': 42, 'carbs': 88, 'fat': 24},
                {'name': 'Beef Nihari with Naan', 'calories': 820, 'protein': 48, 'carbs': 72, 'fat': 35},
                {'name': 'Mutton Karahi with Rice', 'calories': 780, 'protein': 45, 'carbs': 68, 'fat': 38},
                {'name': 'Pasta with Cream Sauce', 'calories': 680, 'protein': 25, 'carbs': 82, 'fat': 28},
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
            ]
        }
        
        self.snacks = [
            {'name': 'Apple with Almonds', 'calories': 150, 'protein': 4, 'carbs': 20, 'fat': 7},
            {'name': 'Greek Yogurt', 'calories': 120, 'protein': 15, 'carbs': 10, 'fat': 3},
            {'name': 'Protein Shake', 'calories': 180, 'protein': 25, 'carbs': 12, 'fat': 4},
            {'name': 'Mixed Nuts', 'calories': 200, 'protein': 6, 'carbs': 8, 'fat': 16},
            {'name': 'Banana with Peanut Butter', 'calories': 220, 'protein': 7, 'carbs': 28, 'fat': 10},
            {'name': 'Keto Fat Bomb (Coconut)', 'calories': 180, 'protein': 2, 'carbs': 2, 'fat': 18},
            {'name': 'Carrot Sticks with Hummus', 'calories': 140, 'protein': 4, 'carbs': 18, 'fat': 7},
        ]

    def calculate_bmr(self, weight, height, age, gender):
        """Calculate Basal Metabolic Rate"""
        if gender == 'male':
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
        return bmr * activity_multipliers.get(activity_level, 1.2)

    def calculate_target_calories(self, tdee, goal):
        """Calculate target calories based on goal"""
        if goal == 'weight_loss':
            return tdee - 500
        elif goal in ['weight_gain', 'muscle_gain']:
            return tdee + 300
        elif goal in ['maintain_weight', 'improve_energy', 'general_health', 'heart_health', 'better_sleep', 'blood_sugar_control']:
            return tdee
        else:
            return tdee

    def generate_meal_plan(self, target_calories, goal, dietary_pref, has_diabetes):
        """Generate a daily meal plan based on new preferences"""
        meals_per_day = 3
        snacks_per_day = 2
        
        # Determine meal categories based on profile
        if dietary_pref == 'keto':
            primary_category = 'keto'
        elif dietary_pref == 'paleo':
            primary_category = 'paleo'
        elif dietary_pref == 'mediterranean':
            primary_category = 'mediterranean'
        elif has_diabetes or goal == 'blood_sugar_control' or dietary_pref == 'low_carb':
            primary_category = 'diabetic_friendly'
        elif dietary_pref in ['vegetarian', 'vegan']:
            primary_category = 'vegetarian'
        elif goal == 'weight_loss':
            primary_category = 'low_calorie'
        elif goal in ['weight_gain', 'muscle_gain']:
            primary_category = 'high_calorie'
        elif goal == 'heart_health':
            primary_category = 'balanced' # Heart health maps to balanced/low fat
        else:
            primary_category = 'balanced'
        
        # Select meals
        meal_plan = []
        available_meals = self.meals.get(primary_category, self.meals['balanced'])
        
        # Breakfast, Lunch, Dinner
        for i in range(meals_per_day):
            meal = np.random.choice(available_meals)
            meal_plan.append({
                'type': ['breakfast', 'lunch', 'dinner'][i],
                'meal': meal
            })
        
        # Add snacks
        for i in range(snacks_per_day):
            snack = np.random.choice(self.snacks)
            meal_plan.append({
                'type': f'snack_{i+1}',
                'meal': snack
            })
        
        return meal_plan

    def generate_training_data(self, num_samples=2000):
        """Generate synthetic training data"""
        data = []
        
        for i in range(num_samples):
            # Generate random features
            age = np.random.randint(18, 80)
            gender = np.random.choice(['male', 'female'])
            weight = np.random.uniform(50, 150)
            height = np.random.uniform(150, 200)
            activity_level = np.random.choice(self.activity_levels)
            goal = np.random.choice(self.goals)
            dietary_pref = np.random.choice(self.dietary_preferences)
            has_diabetes = np.random.choice([True, False], p=[0.2, 0.8])
            
            # Insulin fields
            uses_insulin = has_diabetes and np.random.choice([True, False], p=[0.6, 0.4])
            insulin_morning = np.random.uniform(0, 50) if uses_insulin else 0.0
            insulin_night = np.random.uniform(0, 50) if uses_insulin else 0.0
            
            # Blood sugar level
            if has_diabetes:
                blood_sugar = np.random.randint(100, 300)
            else:
                blood_sugar = np.random.randint(70, 130)
            
            # Calculate metrics
            bmr = self.calculate_bmr(weight, height, age, gender)
            tdee = self.calculate_tdee(bmr, activity_level)
            target_calories = self.calculate_target_calories(tdee, goal)
            bmi = weight / ((height/100) ** 2)
            
            # Generate meal plan
            meal_plan = self.generate_meal_plan(target_calories, goal, dietary_pref, has_diabetes)
            
            # Create data entry
            data.append({
                'user_id': f'user_{i+1}',
                'age': age,
                'gender': gender,
                'weight_kg': weight,
                'height_cm': height,
                'bmi': round(bmi, 2),
                'activity_level': activity_level,
                'goal': goal,
                'dietary_preference': dietary_pref,
                'has_diabetes': has_diabetes,
                'uses_insulin': uses_insulin,
                'insulin_morning_units': round(insulin_morning, 2),
                'insulin_night_units': round(insulin_night, 2),
                'blood_sugar_level': blood_sugar,
                'bmr': round(bmr, 2),
                'tdee': round(tdee, 2),
                'target_calories': round(target_calories, 2),
                'meal_plan': json.dumps(meal_plan)
            })
        
        return pd.DataFrame(data)
        """Generate training dataset"""
        data = []
        
        for i in range(num_samples):
            # Generate random user profile
            age = np.random.randint(18, 70)
            gender = np.random.choice(['male', 'female'])
            weight = np.random.randint(50, 120)
            height = np.random.randint(150, 190)
            activity_level = np.random.choice(self.activity_levels)
            goal = np.random.choice(self.goals)
            dietary_pref = np.random.choice(self.dietary_preferences)
            has_diabetes = np.random.choice([True, False], p=[0.15, 0.85])
            
            # Calculate nutritional requirements
            bmr = self.calculate_bmr(weight, height, age, gender)
            tdee = self.calculate_tdee(bmr, activity_level)
            target_calories = self.calculate_target_calories(tdee, goal)
            
            # Calculate BMI
            bmi = weight / ((height/100) ** 2)
            
            # Generate meal plan
            meal_plan = self.generate_meal_plan(target_calories, goal, dietary_pref, has_diabetes)
            
            # Create data entry
            data.append({
                'user_id': f'user_{i+1}',
                'age': age,
                'gender': gender,
                'weight_kg': weight,
                'height_cm': height,
                'bmi': round(bmi, 2),
                'activity_level': activity_level,
                'goal': goal,
                'dietary_preference': dietary_pref,
                'has_diabetes': has_diabetes,
                'bmr': round(bmr, 2),
                'tdee': round(tdee, 2),
                'target_calories': round(target_calories, 2),
                'meal_plan': json.dumps(meal_plan)
            })
        
        return pd.DataFrame(data)

    def save_data(self, df, filename='training_data.csv'):
        """Save generated data to CSV"""
        df.to_csv(filename, index=False)
        print(f"OK Training data saved to {filename}")
        print(f"[DATA] Total samples: {len(df)}")
        print(f"\n[CHART] Data Statistics:")
        print(f"   - Age range: {df['age'].min()} - {df['age'].max()}")
        print(f"   - Weight range: {df['weight_kg'].min()} - {df['weight_kg'].max()} kg")
        print(f"   - BMI range: {df['bmi'].min():.2f} - {df['bmi'].max():.2f}")
        print(f"   - Gender distribution: {df['gender'].value_counts().to_dict()}")
        print(f"   - Goal distribution: {df['goal'].value_counts().to_dict()}")


if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print(">> Generating Training Data for Diet Plan AI Model...\n")
    
    generator = DietDataGenerator()
    df = generator.generate_training_data(num_samples=2000)
    generator.save_data(df)
    
    print("\nOK Data generation complete!")
    print("\n[LIST] Sample data preview:")
    print(df.head())
