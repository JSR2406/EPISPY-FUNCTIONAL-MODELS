from typing import TypedDict, Optional, Dict, List
import google.generativeai as genai
from langgraph.graph import StateGraph, START, END
import json
import os
from dotenv import load_dotenv
import joblib
import numpy as np
from utils import get_environmental_data, get_occupation_risk, get_smoking_status


load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# Initialize Gemini model (use the correct format)
llm = genai.GenerativeModel('gemini-2.5-pro')

try:
    MODELS: Dict[str, object] = {
        "Diabetes": joblib.load('model_diabetes.pkl'),
        "Heart Disease": joblib.load('model_heart.pkl'),
        "Hypertension": joblib.load('model_hypertension.pkl'),
        "Cancer": joblib.load('model_cancer.pkl'),
        "Rare Disease": joblib.load('model_rare_disease.pkl')
    }
    SCALER = joblib.load('feature_scaler.pkl')
except FileNotFoundError:
    print("⚠️  Warning: ML models not found. Run 'python data.py' first.")
    MODELS = {}
    SCALER = None


# ============ STATE DEFINITION ============
class HealthState(TypedDict):
    """Shared state flowing through the agent pipeline."""
    # Core inputs
    age: int
    bmi: float
    bp_systolic: int
    raw_symptoms: str

    # New user inputs (optional, can be None)
    location: Optional[str]
    smoking: Optional[str]
    alcohol_weekly: Optional[float]
    exercise_hours: Optional[float]
    sleep_hours: Optional[float]
    occupation: Optional[str]
    family_history: Optional[List[str]]

    # Derived environmental data
    latitude: Optional[float]
    longitude: Optional[float]
    location_name: Optional[str]
    temperature_c: Optional[float]
    humidity: Optional[float]
    weather_conditions: Optional[str]
    aqi: Optional[int]
    aqi_category: Optional[str]
    aqi_color: Optional[str]

    # Parsed features
    parsed_symptoms: Optional[dict]
    risks: Optional[dict]
    recommendations: Optional[list]
    feature_vector: Optional[list]
    error: Optional[str]


# ============ LLM SETUP ============
# ============ LLM SETUP ============





# ============ NODE 1: SYMPTOM PARSER ============
def symptom_parser_node(state: HealthState) -> HealthState:
    """
    Parse raw symptom text into structured features using Gemini.
    """
    try:
        prompt = f"""
You are a medical symptom analyzer. Parse the patient's symptom description and identify which symptoms are present.

Patient's description: "{state["raw_symptoms"]}"

Analyze this text and return a JSON object with these 10 symptom indicators (1 = present/mentioned, 0 = absent/not mentioned):

- chest_pain: Any mention of chest discomfort, tightness, pressure, or pain
- shortness_of_breath: Breathing difficulties, breathlessness, or dyspnea
- fatigue: Tiredness, exhaustion, lack of energy, feeling worn out
- vision_blur: Blurry vision, vision problems, seeing difficulty
- frequent_urination: Urinating often, needing bathroom frequently
- high_thirst: Excessive thirst, always thirsty, dehydration feeling
- weight_loss: Losing weight, weight dropping, unexplained weight change
- headaches: Head pain, migraines, persistent headaches
- dizziness: Feeling dizzy, lightheaded, vertigo, balance issues
- skin_issues: Skin problems, rashes, discoloration, skin changes

IMPORTANT RULES:
1. If symptom is clearly mentioned or implied, set to 1
2. If symptom is explicitly denied (e.g., "no chest pain"), set to 0
3. If not mentioned at all, set to 0
4. Be generous - if uncertain but mentioned, lean toward 1
5. Return ONLY valid JSON, no explanations or markdown

Example: {{"chest_pain": 1, "shortness_of_breath": 0, "fatigue": 1, "vision_blur": 0, "frequent_urination": 0, "high_thirst": 0, "weight_loss": 0, "headaches": 0, "dizziness": 0, "skin_issues": 0}}

Return JSON now:
"""
        
        response = llm.generate_content(prompt)
        response_text = response.text.strip()
        
        # Remove markdown code blocks if present
        response_text = response_text.replace('``````', '').strip()
        
        # Parse JSON response
        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError:
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                print(f"❌ Failed to parse Gemini response: {response_text}")
                parsed = {}
        
        # Normalize to 0/1 ints
        normalized = {}
        symptom_keys = [
            "chest_pain", "shortness_of_breath", "fatigue", "vision_blur",
            "frequent_urination", "high_thirst", "weight_loss",
            "headaches", "dizziness", "skin_issues"
        ]
        
        for key in symptom_keys:
            val = parsed.get(key, 0)
            if isinstance(val, bool):
                normalized[key] = int(val)
            elif isinstance(val, (int, float)):
                normalized[key] = int(round(min(max(val, 0), 1)))
            else:
                normalized[key] = 0
        
        state["parsed_symptoms"] = normalized
        print(f"✅ Parsed symptoms: {sum(normalized.values())} detected")
    
    except Exception as e:
        state["error"] = f"Symptom parser error: {str(e)}"
        print(f"❌ Symptom parser error: {str(e)}")
        state["parsed_symptoms"] = {
            "chest_pain": 0,
            "shortness_of_breath": 0,
            "fatigue": 0,
            "vision_blur": 0,
            "frequent_urination": 0,
            "high_thirst": 0,
            "weight_loss": 0,
            "headaches": 0,
            "dizziness": 0,
            "skin_issues": 0
        }
    
    return state


# ============ NODE 2: CONTEXT ENRICHER (ENV + LIFESTYLE) ============
def context_enricher_node(state: HealthState) -> HealthState:
    """
    Enrich state with environmental, lifestyle, occupational, and family history features.
    - Calls external APIs (geocoding, weather, AQI) if location is provided.
    - Maps categorical lifestyle inputs to numeric features.
    """
    try:
        # 1) Environmental data from location
        if state.get("location"):
            env = get_environmental_data(state["location"])
            state["latitude"] = env["latitude"]
            state["longitude"] = env["longitude"]
            state["location_name"] = env["location_name"]
            state["temperature_c"] = env["weather"]["temperature_c"]
            state["humidity"] = env["weather"]["humidity"]
            state["weather_conditions"] = env["weather"]["conditions"]
            state["aqi"] = env["aqi"]["aqi"]
            state["aqi_category"] = env["aqi"]["category"]
            state["aqi_color"] = env["aqi"]["color"]
        else:
            # Defaults if no location
            state["latitude"] = 37.0902
            state["longitude"] = -95.7129
            state["location_name"] = "Unknown"
            state["temperature_c"] = 22.0
            state["humidity"] = 50.0
            state["weather_conditions"] = "Unknown"
            state["aqi"] = 50
            state["aqi_category"] = "Good"
            state["aqi_color"] = "🟢"
        
        # 2) Lifestyle mappings
        smoking_numeric = get_smoking_status(state.get("smoking") or "Never")
        alcohol_weekly = state.get("alcohol_weekly") or 0.0
        exercise_hours = state.get("exercise_hours") or 0.0
        sleep_hours = state.get("sleep_hours") or 7.0
        
        # Clamp to realistic ranges
        alcohol_weekly = max(0.0, min(alcohol_weekly, 40.0))
        exercise_hours = max(0.0, min(exercise_hours, 20.0))
        sleep_hours = max(3.0, min(sleep_hours, 10.0))
        
        # 3) Occupational mapping
        occupation_risk = get_occupation_risk(state.get("occupation") or "Office Work / Sedentary")
        
        # 4) Family history: count conditions
        family_history = state.get("family_history") or []
        family_history_count = len(family_history)
        
        # Save for feature vector construction
        state["feature_vector"] = [
            # Core vitals
            state["age"],
            state["bmi"],
            state["bp_systolic"],
            
            # Environmental
            state["latitude"],
            state["longitude"],
            state["aqi"],
            state["temperature_c"],
            state["humidity"],
            
            # Lifestyle
            smoking_numeric,
            alcohol_weekly,
            exercise_hours,
            sleep_hours,
            
            # Occupational & Genetic
            occupation_risk,
            family_history_count,
            
            # Symptoms
            state.get("parsed_symptoms", {}).get("chest_pain", 0),
            state.get("parsed_symptoms", {}).get("shortness_of_breath", 0),
            state.get("parsed_symptoms", {}).get("fatigue", 0),
            state.get("parsed_symptoms", {}).get("vision_blur", 0),
            state.get("parsed_symptoms", {}).get("frequent_urination", 0),
            state.get("parsed_symptoms", {}).get("high_thirst", 0),
            state.get("parsed_symptoms", {}).get("weight_loss", 0),
            state.get("parsed_symptoms", {}).get("headaches", 0),
            state.get("parsed_symptoms", {}).get("dizziness", 0),
            state.get("parsed_symptoms", {}).get("skin_issues", 0),
        ]
    
    except Exception as e:
        state["error"] = f"Context enricher error: {str(e)}"
    
    return state


# ============ NODE 3: RISK PREDICTOR ============
def risk_predictor_node(state: HealthState) -> HealthState:
    """
    Predict disease risks using trained RandomForest models.
    Uses the extended 22-feature vector and shared StandardScaler.
    """
    try:
        import warnings
        warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
        
        if SCALER is None or not MODELS:
            raise RuntimeError("Models or scaler not loaded.")
        
        if not state.get("feature_vector"):
            raise RuntimeError("Feature vector missing from state.")
        
        # Scale features (same scaler as training)
        
        features_scaled = SCALER.transform(np.array([state["feature_vector"]]))[0]

        
        # Get predictions from each model (probability of having disease)
        risks = {}
        for disease_name, model in MODELS.items():
            prob_positive = model.predict_proba(np.array([features_scaled]).reshape(1, -1))[0][1]

            risks[disease_name] = int(round(prob_positive * 100))
        
        state["risks"] = risks
    
    except Exception as e:
        state["error"] = f"Risk predictor error: {str(e)}"
        # Fallback: moderate risks if something fails
        state["risks"] = {disease: 25 for disease in (MODELS.keys() or ["Diabetes", "Heart Disease", "Hypertension", "Cancer", "Rare Disease"])}
    
    return state


# ============ NODE 4: ACTION PLANNER ============
def action_planner_node(state: HealthState) -> HealthState:
    """
    Generate prioritized action plan based on disease risks + environment + lifestyle.
    """
    try:
        sorted_risks = sorted(state["risks"].items(), key=lambda x: x[1], reverse=True)
        top_3 = sorted_risks[:3]
        
        risks_text = "\n".join([f"- {disease}: {risk}%" for disease, risk in top_3])
        
        env_text = f"""
Location: {state.get('location_name', 'Unknown')}
Air Quality: {state.get('aqi')} ({state.get('aqi_category')})
Weather: {state.get('temperature_c')}°C, {state.get('humidity')}% humidity, {state.get('weather_conditions')}
"""
        
        lifestyle_text = f"""
Smoking: {state.get('smoking') or 'Not provided'}
Alcohol (drinks/week): {state.get('alcohol_weekly') or 0}
Exercise (hrs/week): {state.get('exercise_hours') or 0}
Sleep (hrs/night): {state.get('sleep_hours') or 7}
Occupation: {state.get('occupation') or 'Not provided'}
Family history: {', '.join(state.get('family_history') or []) or 'None reported'}
"""
        
        prompt = f"""
You are a preventive health advisor. Based on:
1) Disease risk scores
2) Environmental context (AQI, weather)
3) Lifestyle factors (smoking, alcohol, exercise, sleep)
4) Family history

Generate a JSON object with a "recommendations" array of 4-6 highly actionable, personalized items.

Each item must have:
- "action": short imperative sentence (e.g., "Schedule a heart checkup with a cardiologist")
- "urgency": one of "immediate" | "high" | "medium" | "low"
- "reason": 1-2 sentence explanation referencing specific risk values or factors
- "category": one of "screening" | "lifestyle" | "environment" | "medical_followup"

Place special emphasis on:
- High-risk diseases (>70%)
- Modifiable lifestyle risks (smoking, exercise, alcohol, sleep)
- Environmental risks if AQI is >100 or temperature extremes

INPUT - Disease risks:
{risks_text}

INPUT - Environment:
{env_text}

INPUT - Lifestyle:
{lifestyle_text}

Return ONLY valid JSON, no explanations or markdown code blocks.
"""
        
        response = llm.generate_content(prompt)
        response_text = response.text.strip()
        
        # Remove markdown code blocks if present
        response_text = response_text.replace('``````', '').strip()
        
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            result = json.loads(json_match.group(0)) if json_match else {"recommendations": []}
        
        recs = result.get("recommendations", [])
        
        # Basic sanitization
        clean_recs = []
        for rec in recs:
            clean_recs.append({
                "action": rec.get("action", "Consult with a healthcare provider for a detailed evaluation."),
                "urgency": rec.get("urgency", "medium"),
                "reason": rec.get("reason", "Your overall risk profile and environment suggest further assessment."),
                "category": rec.get("category", "medical_followup")
            })
        
        state["recommendations"] = clean_recs
    
    except Exception as e:
        state["error"] = f"Action planner error: {str(e)}"
        state["recommendations"] = [{
            "action": "Consult with a healthcare provider",
            "urgency": "high",
            "reason": "Comprehensive health checkup recommended given available risk factors.",
            "category": "medical_followup"
        }]
    
    return state

# ============ BUILD LANGGRAPH ============
def build_health_graph():
    """Construct the LangGraph workflow."""
    graph = StateGraph(HealthState)
    
    # Add nodes
    graph.add_node("symptom_parser", symptom_parser_node)
    graph.add_node("context_enricher", context_enricher_node)
    graph.add_node("risk_predictor", risk_predictor_node)
    graph.add_node("action_planner", action_planner_node)
    
    # Define flow
    graph.add_edge(START, "symptom_parser")
    graph.add_edge("symptom_parser", "context_enricher")
    graph.add_edge("context_enricher", "risk_predictor")
    graph.add_edge("risk_predictor", "action_planner")
    graph.add_edge("action_planner", END)
    
    return graph.compile()


# ============ HEALTH AGENTS ORCHESTRATOR ============
class HealthAgents:
    """Global singleton for managing the health prediction pipeline."""
    
    def __init__(self):
        self.app = build_health_graph()
    
    def predict(
        self,
        age: int,
        bmi: float,
        bp_systolic: int,
        symptoms: str,
        location: Optional[str] = None,
        smoking: Optional[str] = None,
        alcohol_weekly: Optional[float] = None,
        exercise_hours: Optional[float] = None,
        sleep_hours: Optional[float] = None,
        occupation: Optional[str] = None,
        family_history: Optional[list] = None
    ) -> dict:
        """Run the full pipeline and return results."""
        initial_state: HealthState = {
            "age": age,
            "bmi": bmi,
            "bp_systolic": bp_systolic,
            "raw_symptoms": symptoms,
            
            "location": location,
            "smoking": smoking,
            "alcohol_weekly": alcohol_weekly,
            "exercise_hours": exercise_hours,
            "sleep_hours": sleep_hours,
            "occupation": occupation,
            "family_history": family_history or [],
            
            "latitude": None,
            "longitude": None,
            "location_name": None,
            "temperature_c": None,
            "humidity": None,
            "weather_conditions": None,
            "aqi": None,
            "aqi_category": None,
            "aqi_color": None,
            
            "parsed_symptoms": None,
            "risks": None,
            "recommendations": None,
            "feature_vector": None,
            "error": None
        }
        
        final_state = self.app.invoke(initial_state)
        
        return {
            "age": final_state["age"],
            "bmi": final_state["bmi"],
            "bp_systolic": final_state["bp_systolic"],
            "location": final_state.get("location"),
            "location_name": final_state.get("location_name"),
            "environment": {
                "latitude": final_state.get("latitude"),
                "longitude": final_state.get("longitude"),
                "temperature_c": final_state.get("temperature_c"),
                "humidity": final_state.get("humidity"),
                "weather_conditions": final_state.get("weather_conditions"),
                "aqi": final_state.get("aqi"),
                "aqi_category": final_state.get("aqi_category"),
                "aqi_color": final_state.get("aqi_color"),
            },
            "lifestyle": {
                "smoking": final_state.get("smoking"),
                "alcohol_weekly": final_state.get("alcohol_weekly"),
                "exercise_hours": final_state.get("exercise_hours"),
                "sleep_hours": final_state.get("sleep_hours"),
                "occupation": final_state.get("occupation"),
                "family_history": final_state.get("family_history"),
            },
            "parsed_symptoms": final_state["parsed_symptoms"],
            "risks": final_state["risks"],
            "recommendations": final_state["recommendations"],
            "error": final_state["error"]
        }


# Global instance (load once, reuse in FastAPI)
health_agents = HealthAgents()
