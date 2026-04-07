import streamlit as st
import pandas as pd
from diet_recommender import DietRecommender
import plotly.graph_objects as go
import time

# Page Configuration
st.set_page_config(
    page_title="AI Diet Planner",
    page_icon="[FOOD]",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        height: 3em;
        border-radius: 10px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    h1, h2, h3 {
        color: #1f1f1f;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize Recommender
@st.cache_resource
def load_recommender():
    return DietRecommender()

try:
    recommender = load_recommender()
    model_loaded = True
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.warning("Please define sure you have run 'setup_and_run.py' to generate data and train the model.")
    model_loaded = False

# Sidebar for User Input
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2921/2921822.png", width=100)
    st.title("User Profile [USER]")
    st.markdown("---")
    
    first_name = st.text_input("Name", "Guest User")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=80, value=25)
        gender = st.selectbox("Gender", ["Male", "Female"])
    
    with col2:
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
        height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0)
    
    activity_level = st.select_slider(
        "Activity Level",
        options=["sedentary", "lightly_active", "moderately_active", "very_active", "extremely_active"],
        value="moderately_active"
    )
    
    goal = st.selectbox(
        "Health Goal 🎯",
        [
            "weight_loss", "weight_gain", "muscle_gain", "maintain_weight",
            "blood_sugar_control", "improve_energy", "better_sleep", 
            "general_health", "heart_health"
        ]
    )
    
    dietary_pref = st.selectbox(
        "Dietary Preference 🍎",
        [
            "balanced_diet", "vegetarian", "vegan", "keto", "paleo", 
            "gluten_free", "dairy_free", "low_carb", "mediterranean"
        ]
    )
    
    has_diabetes = st.checkbox("I have Diabetes 🍬")
    
    st.markdown("---")
    generate_btn = st.button("Generate Diet Plan [ROCKET]")

# Main Content
st.title("[FOOD] AI Personalized Diet Planner")
st.markdown("Welcome to your personal AI nutritionist. Fill in your details in the sidebar to get a custom meal plan.")

if generate_btn and model_loaded:
    with st.spinner("Analyzing your profile and generating best meal plan..."):
        # Simulate processing time for UX
        time.sleep(1)
        
        # Prepare user profile
        user_profile = {
            'age': age,
            'gender': gender.lower(),
            'weight_kg': weight,
            'height_cm': height,
            'activity_level': activity_level,
            'goal': goal,
            'dietary_preference': dietary_pref,
            'has_diabetes': has_diabetes
        }
        
        # Generate Plan
        try:
            plan = recommender.generate_meal_plan(user_profile, num_days=7)
            
            # --- Display Results ---
            
            # 1. Health Metrics Section
            st.header("[DATA] Your Health Analysis")
            metrics = plan['health_metrics']
            
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("BMI Score", f"{metrics['bmi']}", delta="Normal" if 18.5 <= metrics['bmi'] <= 24.9 else "Check Info")
            with m2:
                st.metric("Daily Calories", f"{int(metrics['target_calories'])} kcal", "Target")
            with m3:
                st.metric("BMR", f"{int(metrics['bmr'])} kcal")
            with m4:
                st.metric("TDEE", f"{int(metrics['tdee'])} kcal")
            
            st.info(f"**Recommended Plan Strategy:** {plan['recommended_plan_type'].replace('_', ' ').title()}")
            
            # 2. Weekly Meal Plan
            st.markdown("---")
            st.header("[CALENDAR] Your 7-Day Meal Plan")

            # Create full-week calendar table for download (all days + all meal times)
            weekly_calendar_rows = []
            for day_idx, day_data in enumerate(plan['weekly_plan'], start=1):
                for meal in day_data['meals']:
                    food = meal['food']
                    weekly_calendar_rows.append({
                        "Day": f"Day {day_idx}",
                        "Date": day_data["date"],
                        "Time": meal["time"],
                        "Meal Type": meal["meal_type"],
                        "Food Item": food["name"],
                        "Calories (kcal)": food["calories"],
                        "Protein (g)": food["protein"],
                        "Carbs (g)": food["carbs"],
                        "Fat (g)": food["fat"]
                    })

            weekly_calendar_df = pd.DataFrame(weekly_calendar_rows)
            csv_data = weekly_calendar_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Full 7-Day Calendar (CSV)",
                data=csv_data,
                file_name=f"{first_name.strip().replace(' ', '_') or 'user'}_7_day_meal_calendar.csv",
                mime="text/csv"
            )
            
            # Tabs for each day
            days = [f"Day {i+1}" for i in range(7)]
            day_tabs = st.tabs(days)
            
            for i, tab in enumerate(day_tabs):
                day_data = plan['weekly_plan'][i]
                with tab:
                    st.subheader(f"{day_data['date']}")
                    
                    # Create a dataframe for the day's meals
                    meals_data = []
                    for meal in day_data['meals']:
                        food = meal['food']
                        meals_data.append({
                            "Time": meal['time'],
                            "Type": meal['meal_type'],
                            "Food Item": food['name'],
                            "Calories": f"{food['calories']} kcal",
                            "Protein": f"{food['protein']}g",
                            "Carbs": f"{food['carbs']}g",
                            "Fat": f"{food['fat']}g"
                        })
                    
                    df_meals = pd.DataFrame(meals_data)
                    st.table(df_meals)
                    
                    # Daily Summary
                    totals = day_data['daily_totals']
                    col_sum1, col_sum2 = st.columns([1, 1])
                    with col_sum1:
                        st.markdown("### Daily Nutrition Total")
                        st.write(f"**Calories:** {totals['calories']}")
                        st.write(f"**Protein:** {totals['protein']}g")
                        st.write(f"**Carbs:** {totals['carbs']}g")
                        st.write(f"**Fat:** {totals['fat']}g")
                    
                    # Chart for Nutrients
                    with col_sum2:
                        labels = ['Protein', 'Carbs', 'Fat']
                        values = [totals['protein'], totals['carbs'], totals['fat']]
                        
                        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
                        fig.update_layout(height=300, margin=dict(t=0, b=0, l=0, r=0))
                        st.plotly_chart(fig, use_container_width=True)

            st.success("Plan Generated Successfully! You can save this page or screenshot it.")
            
        except Exception as e:
            st.error(f"An error occurred during generation: {e}")

elif not model_loaded:
    st.error("Model files not found. Please setup the project first.")
else:
    st.info("👈 Please enter your details in the sidebar and click Generate.")
