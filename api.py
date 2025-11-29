from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from agents import health_agents
import uvicorn


# Initialize FastAPI
app = FastAPI(
    title="Predictive Health Guardian API",
    version="2.0",
    description="AI-powered 10-year disease risk prediction with environmental and lifestyle factors"
)

# CORS middleware (for Streamlit integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ REQUEST/RESPONSE MODELS ============

class PredictRequest(BaseModel):
    """Enhanced prediction request with environmental and lifestyle factors."""
    # Core vitals (required)
    age: int = Field(..., ge=18, le=100, description="Patient age in years")
    bmi: float = Field(..., ge=10.0, le=50.0, description="Body Mass Index (kg/m²)")
    bp_systolic: int = Field(..., ge=80, le=200, description="Systolic blood pressure (mmHg)")
    symptoms: str = Field(..., min_length=1, description="Raw symptom description text")
    
    # Environmental (optional)
    location: Optional[str] = Field(None, description="City name or ZIP code for environmental data")
    
    # Lifestyle (optional)
    smoking: Optional[str] = Field(None, description="Smoking status: 'Never', 'Former (quit)', 'Current Smoker'")
    alcohol_weekly: Optional[float] = Field(None, ge=0, le=40, description="Alcoholic drinks per week")
    exercise_hours: Optional[float] = Field(None, ge=0, le=20, description="Exercise hours per week")
    sleep_hours: Optional[float] = Field(None, ge=3, le=12, description="Sleep hours per night")
    
    # Occupational (optional)
    occupation: Optional[str] = Field(None, description="Occupation category")
    
    # Genetic (optional)
    family_history: Optional[List[str]] = Field(None, description="List of family conditions: Diabetes, Heart Disease, Cancer, Hypertension")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 45,
                "bmi": 28.5,
                "bp_systolic": 140,
                "symptoms": "Chest pain, shortness of breath, occasional dizziness",
                "location": "Los Angeles",
                "smoking": "Former (quit)",
                "alcohol_weekly": 5.0,
                "exercise_hours": 2.0,
                "sleep_hours": 6.5,
                "occupation": "Office Work / Sedentary",
                "family_history": ["Heart Disease", "Hypertension"]
            }
        }


class EnvironmentData(BaseModel):
    """Environmental context data."""
    latitude: Optional[float]
    longitude: Optional[float]
    temperature_c: Optional[float]
    humidity: Optional[float]
    weather_conditions: Optional[str]
    aqi: Optional[int]
    aqi_category: Optional[str]
    aqi_color: Optional[str]


class LifestyleData(BaseModel):
    """Lifestyle and occupational data."""
    smoking: Optional[str]
    alcohol_weekly: Optional[float]
    exercise_hours: Optional[float]
    sleep_hours: Optional[float]
    occupation: Optional[str]
    family_history: Optional[List[str]]


class Recommendation(BaseModel):
    """Single health recommendation."""
    action: str
    urgency: str
    reason: str
    category: str


class PredictResponse(BaseModel):
    """Enhanced prediction response with all context."""
    # Core inputs
    age: int
    bmi: float
    bp_systolic: int
    location: Optional[str]
    location_name: Optional[str]
    
    # Environmental context
    environment: EnvironmentData
    
    # Lifestyle context
    lifestyle: LifestyleData
    
    # Analysis results
    parsed_symptoms: Dict[str, int]
    risks: Dict[str, int]
    recommendations: List[Recommendation]
    
    # Error handling
    error: Optional[str] = None


# ============ ROUTES ============

@app.get("/")
def root():
    """API root endpoint."""
    return {
        "name": "Predictive Health Guardian API",
        "version": "2.0",
        "status": "operational",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "ok",
        "models_loaded": len(health_agents.app.nodes) > 0,
        "version": "2.0"
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Main prediction endpoint.
    
    Takes vitals + symptoms + optional environmental/lifestyle factors,
    runs LangGraph pipeline with 4 agents:
    1. SymptomParser: Parse raw symptoms into structured flags
    2. ContextEnricher: Fetch weather/AQI, map lifestyle factors
    3. RiskPredictor: Run 5 RandomForest models (22 features)
    4. ActionPlanner: Generate prioritized recommendations
    
    Returns disease risks (0-100%) + personalized action plan.
    """
    try:
        result = health_agents.predict(
            age=request.age,
            bmi=request.bmi,
            bp_systolic=request.bp_systolic,
            symptoms=request.symptoms,
            location=request.location,
            smoking=request.smoking,
            alcohol_weekly=request.alcohol_weekly,
            exercise_hours=request.exercise_hours,
            sleep_hours=request.sleep_hours,
            occupation=request.occupation,
            family_history=request.family_history
        )
        
        return PredictResponse(
            age=result["age"],
            bmi=result["bmi"],
            bp_systolic=result["bp_systolic"],
            location=result.get("location"),
            location_name=result.get("location_name"),
            environment=EnvironmentData(**result["environment"]),
            lifestyle=LifestyleData(**result["lifestyle"]),
            parsed_symptoms=result["parsed_symptoms"],
            risks=result["risks"],
            recommendations=[Recommendation(**rec) for rec in result["recommendations"]],
            error=result["error"]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction pipeline error: {str(e)}")


@app.post("/predict/simple")
def predict_simple(
    age: int,
    bmi: float,
    bp_systolic: int,
    symptoms: str
):
    """
    Simplified prediction endpoint (backward compatible with v1.0).
    Only requires core vitals + symptoms.
    """
    try:
        result = health_agents.predict(
            age=age,
            bmi=bmi,
            bp_systolic=bp_systolic,
            symptoms=symptoms
        )
        
        return {
            "risks": result["risks"],
            "recommendations": result["recommendations"],
            "parsed_symptoms": result["parsed_symptoms"],
            "error": result["error"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/occupations")
def get_occupations():
    """Return list of valid occupation categories."""
    from utils import OCCUPATION_RISK_MAP
    return {
        "occupations": list(OCCUPATION_RISK_MAP.keys()),
        "risk_levels": {
            0: "Low Risk",
            1: "Moderate Risk",
            2: "High Risk"
        }
    }


@app.get("/smoking-options")
def get_smoking_options():
    """Return valid smoking status options."""
    from utils import SMOKING_MAP
    return {"options": list(SMOKING_MAP.keys())}


@app.get("/family-history-conditions")
def get_family_history_conditions():
    """Return valid family history conditions."""
    return {
        "conditions": [
            "Diabetes",
            "Heart Disease",
            "Cancer",
            "Hypertension"
        ]
    }




# ============ RUN SERVER ============

if __name__ == "__main__":
    import sys
    
    # Fix Windows console encoding for emojis
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass
    
    print("=" * 60)
    print("Predictive Health Guardian API v2.0")
    print("=" * 60)
    print("\nFeatures: 22 (Core + Environmental + Lifestyle + Genetic)")
    print("Agents: 4 (SymptomParser -> ContextEnricher -> RiskPredictor -> ActionPlanner)")
    print("Models: 5 (Diabetes, Heart Disease, Hypertension, Cancer, Rare Disease)")
    print("\nAPI ready at http://localhost:8000")
    print("Docs: http://localhost:8000/docs\n")
    print("=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
