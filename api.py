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
    goals: list = Field(..., description="List of health goals")
    dietary_preferences: list = Field(..., description="List of dietary preferences")
    has_diabetes: bool = Field(False, description="True if user has diabetes")
    uses_insulin: bool = Field(False, description="True if user uses insulin")
    insulin_morning_units: float = Field(0.0, ge=0, le=100, description="Morning insulin units")
    insulin_night_units: float = Field(0.0, ge=0, le=100, description="Night insulin units")
    blood_sugar_level: int = Field(100, ge=50, le=400, description="Blood sugar level in mg/dL")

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
