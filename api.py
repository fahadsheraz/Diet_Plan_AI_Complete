from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from diet_recommender import DietRecommender
import uvicorn
import os
from fastapi.middleware.cors import CORSMiddleware

# Initialize App
app = FastAPI(
    title="Diet Plan AI API",
    description="API to generate personalized diet plans using ML",
    version="1.0.0"
)

# Add CORS Middleware to handle cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (change to specific domains for production)
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods (GET, POST, OPTIONS, etc.)
    allow_headers=["*"],  # Allow all headers
)

# Load Model
try:
    recommender = DietRecommender()
    print("OK Model loaded successfully API")
except Exception as e:
    print(f"[ERROR] Error loading model: {e}")
    recommender = None

# --- Data Models (Input Validation) ---

class UserProfile(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Age of the user")
    gender: str = Field(..., pattern="^(male|female)$", description="Gender: male or female")
    weight_kg: float = Field(..., ge=30, le=300, description="Weight in KG")
    height_cm: float = Field(..., ge=100, le=250, description="Height in CM")
    activity_level: str = Field(..., description="sedentary, lightly_active, moderately_active, very_active, extremely_active")
    goal: str = Field(..., description="weight_loss, weight_gain, muscle_gain, maintain_weight, blood_sugar_control, improve_energy, better_sleep, general_health, heart_health")
    dietary_preference: str = Field("balanced_diet", description="balanced_diet, vegetarian, vegan, keto, paleo, gluten_free, dairy_free, low_carb, mediterranean")
    has_diabetes: bool = Field(False, description="True if user has diabetes")

# --- Endpoints ---

@app.get("/")
def home():
    """Health Check Endpoint"""
    return {
        "status": "online",
        "message": "Diet Plan AI API is running! [ROCKET]",
        "docs_url": "/docs"
    }

@app.post("/generate-plan")
def generate_diet_plan(user: UserProfile):
    """
    Generate a 7-day personalized diet plan.
    Send user profile in JSON body.
    """
    if not recommender:
        raise HTTPException(status_code=500, detail="Model not loaded. Check server logs.")
    
    try:
        # Convert Pydantic model to dict
        user_dict = user.dict()
        
        # Generate plan
        plan = recommender.generate_meal_plan(user_dict, num_days=7)
        
        return {
            "status": "success",
            "data": plan
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run server locally
    uvicorn.run(app, host="0.0.0.0", port=8002)
















# from myapp.models import *
# from faker import Faker
# import random

# fake = Faker()

# def seed_db(n=10) -> None:
#     try:
#         departments_objs = Department.objects.all()
#         if not departments_objs.exists():
#             print("No departments found. Please create some departments first.")
#             return

#         for i in range(n):
#             # Select a random department
#             if departments_objs.exists():
#                 random_index = random.randint(0, len(departments_objs) - 1)        
#                 dept = departments_objs[random_index]
#             else: 
#                 dept = None # Should be handled by top check, but safe guard

#             # Generate fake data
#             student_id_str = f'STU-0{random.randint(100, 999)}'
#             student_name = fake.name()
#             student_email = fake.email()
#             student_address = fake.address()
#             student_age = random.randint(18, 25)
            
#             # Create studentID object
#             student_id_obj = studentID.objects.create(student_id=student_id_str)
            
#             # Create student object
#             student.objects.create(
#                 student_id=student_id_obj,
#                 student_name=student_name,
#                 student_email=student_email,
#                 student_address=student_address,
#                 student_age=student_age,
#                 department=dept
#             )
#         print(f"Successfully seeded {n} student records.")
#     except Exception as e:
#         print(f"Error during seeding: {e}")


# def create_subject_marks(n=10) -> None:
#     try:
#         students_objs = student.objects.all()
#         if not students_objs.exists():
#             print("No students found. Please create some students first.")
#             return
            
#         subjects = subject.objects.all()
#         if not subjects.exists():
#             print("No subjects found. Please create some subjects first.")
#             return

#         for student_obj in students_objs:
#             for sub in subjects:
#                 subject_marks.objects.get_or_create(
#                     student=student_obj,
#                     subject=sub,
#                     defaults={'marks': random.randint(0, 100)}
#                 )
#         print("Successfully seeded subject marks records.")
#     except Exception as e:
#         print(f"Error during seeding: {e}")