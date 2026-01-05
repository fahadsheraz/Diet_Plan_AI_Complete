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
