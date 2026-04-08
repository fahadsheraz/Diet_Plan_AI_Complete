"""
Diet plan recommendation engine backed by the Pakistani meal-plan dataset.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os

import joblib
import numpy as np
import pandas as pd

from diet_data_utils import (
    DEFAULT_DATASET_PATH,
    canonical_to_display_preference,
    classify_meal_plan,
    meal_plan_totals,
    normalize_activity_level,
    normalize_bool,
    normalize_dataframe,
    normalize_dietary_preference,
    normalize_gender,
    normalize_goal,
)
from train_model import MODEL_METADATA_FILENAME, train_from_dataset


class DietRecommender:
    def __init__(self, model_dir="models", dataset_path=DEFAULT_DATASET_PATH):
        self.model_dir = model_dir
        self.dataset_path = dataset_path
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = []
        self.reference_data = pd.DataFrame()
        self.dataset_mtime = None

        self.ensure_fresh_state(force_reload=True)

    def _get_dataset_mtime(self) -> float:
        if not os.path.exists(self.dataset_path):
            raise RuntimeError(f"Dataset not found: {self.dataset_path}")
        return os.path.getmtime(self.dataset_path)

    def _get_model_metadata_path(self) -> str:
        return os.path.join(self.model_dir, MODEL_METADATA_FILENAME)

    def _read_model_metadata(self) -> dict:
        metadata_path = self._get_model_metadata_path()
        if not os.path.exists(metadata_path):
            return {}

        try:
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                return json.load(metadata_file)
        except Exception:
            return {}

    def _has_model_artifacts(self) -> bool:
        required_artifacts = [
            os.path.join(self.model_dir, "diet_model.pkl"),
            os.path.join(self.model_dir, "scaler.pkl"),
            os.path.join(self.model_dir, "label_encoders.pkl"),
            os.path.join(self.model_dir, "feature_columns.pkl"),
        ]
        return all(os.path.exists(path) for path in required_artifacts)

    def _model_is_stale(self, dataset_mtime: float) -> bool:
        if not self._has_model_artifacts():
            return True

        metadata = self._read_model_metadata()
        metadata_dataset_mtime = metadata.get("dataset_mtime")
        if metadata_dataset_mtime is not None:
            return float(metadata_dataset_mtime) != float(dataset_mtime)

        artifact_paths = [
            os.path.join(self.model_dir, "diet_model.pkl"),
            os.path.join(self.model_dir, "scaler.pkl"),
            os.path.join(self.model_dir, "label_encoders.pkl"),
            os.path.join(self.model_dir, "feature_columns.pkl"),
        ]
        newest_artifact_mtime = min(os.path.getmtime(path) for path in artifact_paths)
        return newest_artifact_mtime < dataset_mtime

    def ensure_fresh_state(self, force_reload=False):
        dataset_mtime = self._get_dataset_mtime()
        dataset_changed = self.dataset_mtime is None or self.dataset_mtime != dataset_mtime
        should_retrain = self._model_is_stale(dataset_mtime)

        if should_retrain:
            print("Dataset change detected. Auto-training model...")
            accuracy = train_from_dataset(dataset_path=self.dataset_path, model_dir=self.model_dir)
            if accuracy is None:
                raise RuntimeError("Auto-training failed because the dataset could not be loaded.")
            force_reload = True

        if force_reload or dataset_changed or self.model is None or self.reference_data.empty:
            self._load_model_artifacts(self.model_dir)
            self.reference_data = self._load_reference_data(self.dataset_path)
            self.dataset_mtime = dataset_mtime

    def _load_model_artifacts(self, model_dir: str):
        try:
            self.model = joblib.load(f"{model_dir}/diet_model.pkl")
            self.scaler = joblib.load(f"{model_dir}/scaler.pkl")
            self.label_encoders = joblib.load(f"{model_dir}/label_encoders.pkl")
            self.feature_columns = joblib.load(f"{model_dir}/feature_columns.pkl")

            if hasattr(self.model, "n_jobs"):
                self.model.n_jobs = 1

            print("Model loaded successfully.")
        except Exception as exc:
            print(f"Error loading model: {exc}")
            raise

    def _load_reference_data(self, dataset_path: str) -> pd.DataFrame:
        try:
            raw_df = pd.read_csv(dataset_path)
        except Exception as exc:
            raise RuntimeError(f"Unable to load recommendation dataset: {exc}") from exc

        data = normalize_dataframe(raw_df)
        if data.empty:
            raise RuntimeError("Recommendation dataset is empty.")

        print(f"Loaded {len(data)} reference meal plans from dataset.")
        return data

    def calculate_bmr(self, weight, height, age, gender):
        if gender == "male":
            return 10 * weight + 6.25 * height - 5 * age + 5
        return 10 * weight + 6.25 * height - 5 * age - 161

    def calculate_tdee(self, bmr, activity_level):
        activity_multipliers = {
            "sedentary": 1.2,
            "lightly_active": 1.375,
            "moderately_active": 1.55,
            "very_active": 1.725,
            "extremely_active": 1.9,
        }
        return bmr * activity_multipliers.get(activity_level, 1.2)

    def calculate_target_calories(self, tdee, goal):
        if goal == "weight_loss":
            return tdee - 500
        if goal in {"weight_gain", "muscle_gain"}:
            return tdee + 500
        return tdee

    def _normalize_user_profile(self, user_profile):
        profile = dict(user_profile)

        raw_goals = profile.get("goals", profile.get("goal", "general_health"))
        if not isinstance(raw_goals, list):
            raw_goals = [raw_goals]
        normalized_goals = []
        for goal in raw_goals:
            normalized_goal = normalize_goal(goal)
            if normalized_goal and normalized_goal not in normalized_goals:
                normalized_goals.append(normalized_goal)
        if not normalized_goals:
            normalized_goals = ["general_health"]
        primary_goal = normalized_goals[0]

        raw_dietary_prefs = profile.get(
            "dietary_preferences",
            profile.get("dietary_preference", "balanced"),
        )
        if not isinstance(raw_dietary_prefs, list):
            raw_dietary_prefs = [raw_dietary_prefs]
        normalized_dietary_prefs = []
        for pref in raw_dietary_prefs:
            normalized_pref = normalize_dietary_preference(pref)
            if normalized_pref and normalized_pref not in normalized_dietary_prefs:
                normalized_dietary_prefs.append(normalized_pref)
        if not normalized_dietary_prefs:
            normalized_dietary_prefs = ["balanced"]
        primary_pref = normalized_dietary_prefs[0]

        profile["age"] = int(profile.get("age", 25))
        profile["gender"] = normalize_gender(profile.get("gender", "male"))
        profile["weight_kg"] = float(profile.get("weight_kg", 70))
        profile["height_cm"] = float(profile.get("height_cm", 170))
        profile["activity_level"] = normalize_activity_level(profile.get("activity_level", "moderately_active"))
        profile["goal"] = normalize_goal(primary_goal)
        profile["goals"] = normalized_goals
        profile["dietary_preference"] = normalize_dietary_preference(primary_pref)
        profile["dietary_preferences"] = normalized_dietary_prefs
        profile["has_diabetes"] = normalize_bool(profile.get("has_diabetes", False))
        profile["uses_insulin"] = normalize_bool(profile.get("uses_insulin", False))
        profile["insulin_morning_units"] = float(profile.get("insulin_morning_units", 0.0) or 0.0)
        profile["insulin_night_units"] = float(profile.get("insulin_night_units", 0.0) or 0.0)
        profile["blood_sugar_level"] = int(float(profile.get("blood_sugar_level", 100) or 100))

        if profile["uses_insulin"]:
            profile["has_diabetes"] = True
        else:
            profile["insulin_morning_units"] = 0.0
            profile["insulin_night_units"] = 0.0

        return profile

    def _encode_value(self, encoder_name: str, value: str) -> int:
        encoder = self.label_encoders[encoder_name]
        classes = list(encoder.classes_)

        if value not in classes:
            value = classes[0]

        return int(encoder.transform([value])[0])

    def prepare_user_features(self, user_profile):
        profile = self._normalize_user_profile(user_profile)

        bmi = profile["weight_kg"] / ((profile["height_cm"] / 100) ** 2)
        bmr = self.calculate_bmr(
            profile["weight_kg"],
            profile["height_cm"],
            profile["age"],
            profile["gender"],
        )
        tdee = self.calculate_tdee(bmr, profile["activity_level"])
        target_calories = self.calculate_target_calories(tdee, profile["goal"])

        features = {
            "age": profile["age"],
            "weight_kg": profile["weight_kg"],
            "height_cm": profile["height_cm"],
            "bmi": bmi,
            "gender_encoded": self._encode_value("gender", profile["gender"]),
            "activity_level_encoded": self._encode_value("activity_level", profile["activity_level"]),
            "goal_encoded": self._encode_value("goal", profile["goal"]),
            "dietary_preference_encoded": self._encode_value(
                "dietary_preference",
                profile["dietary_preference"],
            ),
            "has_diabetes_int": int(profile["has_diabetes"]),
            "uses_insulin_int": int(profile["uses_insulin"]),
            "insulin_morning_units": profile["insulin_morning_units"],
            "insulin_night_units": profile["insulin_night_units"],
            "blood_sugar_level": profile["blood_sugar_level"],
            "bmr": bmr,
            "tdee": tdee,
            "target_calories": target_calories,
        }

        X = pd.DataFrame([features])[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)

        return profile, X_scaled, target_calories, bmi, bmr, tdee

    def _filter_candidates(self, profile: dict, num_days: int) -> pd.DataFrame:
        candidates = self.reference_data.copy()
        selected_preferences = set(profile["dietary_preferences"])
        selected_goals = set(profile["goals"])

        exact_preference = candidates[candidates["dietary_preference"].isin(selected_preferences)]
        if not exact_preference.empty:
            candidates = exact_preference

        exact_goal = candidates[candidates["goal"].isin(selected_goals)]
        if len(exact_goal) >= min(num_days, 3):
            candidates = exact_goal

        diabetes_match = candidates[candidates["has_diabetes"] == profile["has_diabetes"]]
        if len(diabetes_match) >= min(num_days, 3):
            candidates = diabetes_match

        insulin_match = candidates[candidates["uses_insulin"] == profile["uses_insulin"]]
        if len(insulin_match) >= min(num_days, 2):
            candidates = insulin_match

        return candidates

    def _rank_candidates(
        self,
        candidates: pd.DataFrame,
        profile: dict,
        predicted_plan_type: str,
        target_calories: float,
        bmi: float,
    ) -> pd.DataFrame:
        ranked = candidates.copy()
        selected_preferences = set(profile["dietary_preferences"])
        selected_goals = set(profile["goals"])

        ranked["target_calorie_gap"] = (ranked["target_calories"] - target_calories).abs()
        ranked["bmi_gap"] = (ranked["bmi"] - bmi).abs()
        ranked["blood_sugar_gap"] = (
            ranked["blood_sugar_level"] - profile["blood_sugar_level"]
        ).abs()
        ranked["age_gap"] = (ranked["age"] - profile["age"]).abs()

        ranked["score"] = 0.0
        ranked["score"] += np.where(
            ranked["dietary_preference"].isin(selected_preferences), 35, 0
        )
        ranked["score"] += np.where(
            ranked["dietary_preference"] == profile["dietary_preference"], 10, 0
        )
        ranked["score"] += np.where(ranked["goal"].isin(selected_goals), 15, 0)
        ranked["score"] += np.where(ranked["goal"] == profile["goal"], 5, 0)
        ranked["score"] += np.where(
            ranked["recommended_plan_type"] == predicted_plan_type, 18, 0
        )
        ranked["score"] += np.where(
            ranked["has_diabetes"] == profile["has_diabetes"], 12, 0
        )
        ranked["score"] += np.where(
            ranked["uses_insulin"] == profile["uses_insulin"], 10, 0
        )
        ranked["score"] += np.where(
            ranked["activity_level"] == profile["activity_level"], 8, 0
        )
        ranked["score"] += np.where(ranked["gender"] == profile["gender"], 4, 0)
        ranked["score"] += np.clip(25 - (ranked["target_calorie_gap"] / 120), 0, None)
        ranked["score"] += np.clip(10 - (ranked["bmi_gap"] * 2.5), 0, None)
        ranked["score"] += np.clip(8 - (ranked["age_gap"] / 6), 0, None)
        ranked["score"] += np.clip(8 - (ranked["blood_sugar_gap"] / 25), 0, None)

        return ranked.sort_values(
            by=["score", "target_calorie_gap", "bmi_gap", "blood_sugar_gap"],
            ascending=[False, True, True, True],
        )

    def _meal_type_label(self, meal_type: str) -> str:
        labels = {
            "breakfast": "Breakfast",
            "lunch": "Lunch",
            "dinner": "Dinner",
            "snack_1": "Morning Snack",
            "snack_2": "Evening Snack",
        }
        return labels.get(meal_type, meal_type.replace("_", " ").title())

    def _meal_time(self, meal_type: str) -> str:
        times = {
            "breakfast": "08:00 AM",
            "snack_1": "11:00 AM",
            "lunch": "01:00 PM",
            "snack_2": "05:00 PM",
            "dinner": "08:00 PM",
        }
        return times.get(meal_type, "09:00 AM")

    def _build_weekly_plan(self, ranked_candidates: pd.DataFrame, num_days: int):
        unique_candidates = ranked_candidates.drop_duplicates("meal_signature")
        if unique_candidates.empty:
            unique_candidates = self.reference_data.drop_duplicates("meal_signature")

        selected_rows = unique_candidates.head(max(num_days, 1)).reset_index(drop=True)
        weekly_plan = []

        for day in range(num_days):
            source_row = selected_rows.iloc[day % len(selected_rows)]
            parsed_meal_plan = source_row["parsed_meal_plan"]

            meals = []
            for item in parsed_meal_plan:
                meal_type = item.get("type", "meal")
                meals.append(
                    {
                        "meal_type": self._meal_type_label(meal_type),
                        "time": self._meal_time(meal_type),
                        "food": item.get("meal", {}),
                    }
                )

            weekly_plan.append(
                {
                    "day": day + 1,
                    "date": (datetime.now() + timedelta(days=day)).strftime("%Y-%m-%d"),
                    "meals": meals,
                    "daily_totals": meal_plan_totals(parsed_meal_plan),
                    "source_user_id": source_row.get("user_id", ""),
                }
            )

        return weekly_plan

    def generate_meal_plan(self, user_profile, num_days=7):
        self.ensure_fresh_state()
        profile, X_scaled, target_calories, bmi, bmr, tdee = self.prepare_user_features(
            user_profile
        )
        predicted_plan_type = self.model.predict(X_scaled)[0]

        candidates = self._filter_candidates(profile, num_days)
        ranked_candidates = self._rank_candidates(
            candidates,
            profile,
            predicted_plan_type,
            target_calories,
            bmi,
        )
        weekly_plan = self._build_weekly_plan(ranked_candidates, num_days)

        return {
            "user_profile": profile,
            "health_metrics": {
                "bmi": round(bmi, 2),
                "bmr": round(bmr, 2),
                "tdee": round(tdee, 2),
                "target_calories": round(target_calories, 2),
            },
            "health_conditions": {
                "has_diabetes": profile["has_diabetes"],
                "uses_insulin": profile["uses_insulin"],
                "insulin_morning": profile["insulin_morning_units"],
                "insulin_night": profile["insulin_night_units"],
                "blood_sugar_level": profile["blood_sugar_level"],
            },
            "recommended_plan_type": predicted_plan_type,
            "meal_category": ", ".join(
                canonical_to_display_preference(pref)
                for pref in profile["dietary_preferences"]
            ),
            "weekly_plan": weekly_plan,
        }

    def print_meal_plan(self, recommendation):
        print("\n" + "=" * 80)
        print("PAKISTANI PERSONALIZED DIET PLAN")
        print("=" * 80)

        profile = recommendation["user_profile"]
        print(f"Goal: {profile['goal']}")
        print(f"Dietary preference: {profile['dietary_preference']}")
        print(f"Recommended plan type: {recommendation['recommended_plan_type']}")

        for day_plan in recommendation["weekly_plan"]:
            print(f"\nDay {day_plan['day']} - {day_plan['date']}")
            print("-" * 80)
            for meal in day_plan["meals"]:
                food = meal["food"]
                print(
                    f"{meal['meal_type']} ({meal['time']}): {food.get('name', 'Meal')} "
                    f"| Calories: {food.get('calories', 0)} "
                    f"| Protein: {food.get('protein', 0)}g "
                    f"| Carbs: {food.get('carbs', 0)}g "
                    f"| Fat: {food.get('fat', 0)}g"
                )
            print(f"Daily totals: {day_plan['daily_totals']}")


if __name__ == "__main__":
    recommender = DietRecommender()

    sample_user = {
        "age": 30,
        "gender": "male",
        "weight_kg": 80,
        "height_cm": 175,
        "activity_level": "moderately_active",
        "goals": ["blood_sugar_control"],
        "dietary_preferences": ["heart_healthy"],
        "has_diabetes": True,
        "uses_insulin": True,
        "insulin_morning_units": 20,
        "insulin_night_units": 12,
        "blood_sugar_level": 145,
    }

    recommendation = recommender.generate_meal_plan(sample_user, num_days=3)
    recommender.print_meal_plan(recommendation)
