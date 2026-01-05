# Diet Plan Recommendation System

A Machine Learning based system that generates personalized diet plans using Random Forest.
Includes a Web Interface (Streamlit) and a REST API (FastAPI).

## 🛠️ Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Data & Train Model (First time only):**
   ```bash
   python sample_data.py
   python train_model.py
   ```

## 🚀 How to Run

### Option 1: Web Interface (UI)
To use the visual dashboard:
```bash
streamlit run app.py
```

### Option 2: API Server (Endpoints)
To start the backend server for mobile/test integration:
```bash
# python -m uvicorn api:app --reload
python -m uvicorn api:app --reload --port 8002
```
- **Live Endpoint:** `http://localhost:8002`
- **Interactive Docs:** `http://localhost:8002/docs`

## 🔌 API Endpoints

### `POST /generate-plan`
Generates a 7-day meal plan.

**Body:**
```json
{
  "age": 25,
  "gender": "male",
  "weight_kg": 75,
  "height_cm": 175,
  "activity_level": "moderately_active",
  "goal": "muscle_gain",
  "dietary_preference": "none",
  "has_diabetes": false
}

## 📂 Project Structure
- `app.py`: Streamlit Web App
- `api.py`: FastAPI Backend
- `diet_recommender.py`: Core Inference Logic
- `train_model.py`: Model Training Script
- `sample_data.py`: Synthetic Data Generator
