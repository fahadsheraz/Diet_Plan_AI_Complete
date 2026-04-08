import time

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from diet_data_utils import DIETARY_PREFERENCE_LABELS, GOAL_LABELS, GOAL_OPTIONS
from diet_recommender import DietRecommender


st.set_page_config(
    page_title="AI Diet Planner",
    page_icon="[FOOD]",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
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
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_recommender():
    return DietRecommender()


try:
    recommender = load_recommender()
    model_loaded = True
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.warning("Please make sure you have trained the project model.")
    model_loaded = False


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
        value="moderately_active",
    )

    goals = st.multiselect(
        "Health Goals",
        GOAL_OPTIONS,
        default=["general_health"],
        format_func=lambda value: GOAL_LABELS.get(value, value.replace("_", " ").title()),
    )

    dietary_prefs = st.multiselect(
        "Dietary Preferences",
        list(DIETARY_PREFERENCE_LABELS.keys()),
        default=["balanced"],
        format_func=lambda value: DIETARY_PREFERENCE_LABELS.get(value, value.replace("_", " ").title()),
    )

    has_diabetes = st.checkbox("I have Diabetes")

    insulin_morning = 0.0
    insulin_night = 0.0
    uses_insulin = "No"

    if has_diabetes:
        st.markdown("---")
        st.subheader("Insulin Information")
        uses_insulin = st.radio("Do you use Insulin?", ["No", "Yes"])

        if uses_insulin == "Yes":
            col_insu1, col_insu2 = st.columns(2)
            with col_insu1:
                insulin_morning = st.number_input(
                    "Morning Insulin (Units)",
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                    step=0.5,
                )
            with col_insu2:
                insulin_night = st.number_input(
                    "Night Insulin (Units)",
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                    step=0.5,
                )

    blood_sugar = st.number_input("Blood Sugar Level (mg/dL)", min_value=50, max_value=400, value=100)

    st.markdown("---")
    generate_btn = st.button("Generate Diet Plan [ROCKET]")


st.title("[FOOD] AI Personalized Diet Planner")
st.markdown(
    "Welcome to your personal AI nutritionist. Fill in your details in the sidebar to get a custom meal plan."
)

if generate_btn and model_loaded:
    with st.spinner("Analyzing your profile and generating best meal plan..."):
        time.sleep(1)

        user_profile = {
            "age": age,
            "gender": gender.lower(),
            "weight_kg": weight,
            "height_cm": height,
            "activity_level": activity_level,
            "goals": goals if goals else ["general_health"],
            "dietary_preferences": dietary_prefs if dietary_prefs else ["balanced"],
            "has_diabetes": has_diabetes or uses_insulin == "Yes",
            "uses_insulin": uses_insulin == "Yes",
            "insulin_morning_units": insulin_morning,
            "insulin_night_units": insulin_night,
            "blood_sugar_level": blood_sugar,
        }

        try:
            plan = recommender.generate_meal_plan(user_profile, num_days=7)

            st.header("[DATA] Your Health Analysis")
            metrics = plan["health_metrics"]

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric(
                    "BMI Score",
                    f"{metrics['bmi']}",
                    delta="Normal" if 18.5 <= metrics["bmi"] <= 24.9 else "Check Info",
                )
            with m2:
                st.metric("Daily Calories", f"{int(metrics['target_calories'])} kcal", "Target")
            with m3:
                st.metric("BMR", f"{int(metrics['bmr'])} kcal")
            with m4:
                st.metric("TDEE", f"{int(metrics['tdee'])} kcal")

            st.markdown("---")
            col_health1, col_health2, col_health3 = st.columns(3)

            with col_health1:
                if plan["health_conditions"].get("has_diabetes"):
                    st.warning("Diabetes: Yes")
                else:
                    st.info("Diabetes: No")

            with col_health2:
                if plan["health_conditions"].get("uses_insulin"):
                    insulin_info = (
                        "Insulin: Yes\n\n"
                        f"Morning: {plan['health_conditions']['insulin_morning']} units\n"
                        f"Night: {plan['health_conditions']['insulin_night']} units"
                    )
                    st.info(insulin_info)
                else:
                    st.info("Insulin: No")

            with col_health3:
                bs_level = plan["health_conditions"].get("blood_sugar_level", 0)
                if bs_level > 125:
                    st.warning(f"Blood Sugar: {bs_level} mg/dL (High)")
                elif bs_level < 70:
                    st.error(f"Blood Sugar: {bs_level} mg/dL (Low)")
                else:
                    st.success(f"Blood Sugar: {bs_level} mg/dL (Normal)")

            st.info(
                f"**Recommended Plan Strategy:** {plan['recommended_plan_type'].replace('_', ' ').title()}"
            )

            st.markdown("---")
            st.header("[CALENDAR] Your 7-Day Meal Plan")

            days = [f"Day {i + 1}" for i in range(len(plan["weekly_plan"]))]
            day_tabs = st.tabs(days)

            for i, tab in enumerate(day_tabs):
                day_data = plan["weekly_plan"][i]
                with tab:
                    st.subheader(f"{day_data['date']}")

                    meals_data = []
                    for meal in day_data["meals"]:
                        food = meal["food"]
                        meals_data.append(
                            {
                                "Time": meal["time"],
                                "Type": meal["meal_type"],
                                "Food Item": food["name"],
                                "Calories": f"{food['calories']} kcal",
                                "Protein": f"{food['protein']}g",
                                "Carbs": f"{food['carbs']}g",
                                "Fat": f"{food['fat']}g",
                            }
                        )

                    df_meals = pd.DataFrame(meals_data)
                    st.table(df_meals)

                    totals = day_data["daily_totals"]
                    col_sum1, col_sum2 = st.columns([1, 1])
                    with col_sum1:
                        st.markdown("### Daily Nutrition Total")
                        st.write(f"**Calories:** {totals['calories']}")
                        st.write(f"**Protein:** {totals['protein']}g")
                        st.write(f"**Carbs:** {totals['carbs']}g")
                        st.write(f"**Fat:** {totals['fat']}g")

                    with col_sum2:
                        labels = ["Protein", "Carbs", "Fat"]
                        values = [totals["protein"], totals["carbs"], totals["fat"]]

                        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.3)])
                        fig.update_layout(height=300, margin=dict(t=0, b=0, l=0, r=0))
                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"nutrition-chart-{i}-{day_data['date']}",
                        )

            st.success("Plan Generated Successfully! You can save this page or screenshot it.")

        except Exception as e:
            st.error(f"An error occurred during generation: {e}")

elif not model_loaded:
    st.error("Model files not found. Please setup the project first.")
else:
    st.info("Please enter your details in the sidebar and click Generate.")
