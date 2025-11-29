import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import json


st.set_page_config(page_title="Predictive Health Guardian", layout="wide", page_icon="🏥")


# ============ CUSTOM CSS ============
st.markdown("""
<style>
    .env-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 5px 0;
    }
    .urgency-immediate {
        background-color: #ff4444;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
    }
    .urgency-high {
        background-color: #ff9800;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
    }
    .urgency-medium {
        background-color: #ffc107;
        color: #333;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
    }
    .urgency-low {
        background-color: #4caf50;
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8em;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ============ HEADER ============
st.title("🏥 Predictive Health Guardian v2.0")
st.markdown("### AI-powered 10-year disease risk prediction with environmental & lifestyle analysis")
st.markdown("*Powered by LangGraph Multi-Agent System + RandomForest ML Models*")


# ============ SIDEBAR: DEMO PRESETS ============
st.sidebar.header("📋 Demo Presets")
preset = st.sidebar.selectbox(
    "Load a demo patient",
    ["Custom Input", "Healthy 30yo (Urban)", "High-risk 45yo (Smoker)", "Diabetic 55yo (Sedentary)", "Senior 70yo (Polluted City)"]
)

# Set defaults based on preset
if preset == "Healthy 30yo (Urban)":
    defaults = {
        "age": 30, "bmi": 22.0, "bp": 118, "symptoms": "I feel great, no health issues",
        "location": "San Francisco", "smoking": "Never", "alcohol": 2.0,
        "exercise": 5.0, "sleep": 7.5, "occupation": "Office Work / Sedentary",
        "family_history": []
    }
elif preset == "High-risk 45yo (Smoker)":
    defaults = {
        "age": 45, "bmi": 28.5, "bp": 145, "symptoms": "Chest pain, shortness of breath, fatigue, occasional dizziness",
        "location": "Chicago", "smoking": "Current Smoker", "alcohol": 10.0,
        "exercise": 1.0, "sleep": 6.0, "occupation": "Physical Labor / Construction",
        "family_history": ["Heart Disease", "Hypertension"]
    }
elif preset == "Diabetic 55yo (Sedentary)":
    defaults = {
        "age": 55, "bmi": 31.0, "bp": 150, "symptoms": "Frequent urination, high thirst, vision blur, fatigue, headaches",
        "location": "Houston", "smoking": "Former (quit)", "alcohol": 3.0,
        "exercise": 0.5, "sleep": 6.5, "occupation": "Office Work / Sedentary",
        "family_history": ["Diabetes", "Hypertension"]
    }
elif preset == "Senior 70yo (Polluted City)":
    defaults = {
        "age": 70, "bmi": 26.0, "bp": 155, "symptoms": "Shortness of breath, fatigue, dizziness, headaches",
        "location": "Los Angeles", "smoking": "Former (quit)", "alcohol": 1.0,
        "exercise": 2.0, "sleep": 7.0, "occupation": "Retail / Service",
        "family_history": ["Heart Disease", "Cancer", "Hypertension"]
    }
else:  # Custom Input
    defaults = {
        "age": 35, "bmi": 25.0, "bp": 120, "symptoms": "Describe your symptoms in detail...",
        "location": "", "smoking": "Never", "alcohol": 0.0,
        "exercise": 0.0, "sleep": 7.0, "occupation": "Office Work / Sedentary",
        "family_history": []
    }


# ============ INPUT FORM ============
st.markdown("---")
st.subheader("📝 Patient Information")

# Row 1: Core vitals
col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=defaults["age"])
with col2:
    bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=50.0, value=defaults["bmi"], step=0.1)
with col3:
    bp_systolic = st.number_input("Blood Pressure - Systolic (mmHg)", min_value=80, max_value=200, value=defaults["bp"])

# Row 2: Symptoms + Location
col1, col2 = st.columns([2, 1])
with col1:
    symptoms = st.text_area("Symptoms (describe in detail)", value=defaults["symptoms"], height=100)
with col2:
    location = st.text_input("📍 Location (City or ZIP)", value=defaults["location"], placeholder="e.g., New York, 90210")
    st.caption("Used to fetch weather, air quality, and environmental risk factors")

st.markdown("---")
st.subheader("🌱 Lifestyle & Health Factors")

# Row 3: Lifestyle factors
col1, col2, col3 = st.columns(3)
with col1:
    smoking = st.selectbox("🚬 Smoking Status", ["Never", "Former (quit)", "Current Smoker"], index=["Never", "Former (quit)", "Current Smoker"].index(defaults["smoking"]))
    alcohol_weekly = st.number_input("🍺 Alcohol (drinks/week)", min_value=0.0, max_value=40.0, value=defaults["alcohol"], step=0.5)

with col2:
    exercise_hours = st.number_input("🏃 Exercise (hours/week)", min_value=0.0, max_value=20.0, value=defaults["exercise"], step=0.5)
    sleep_hours = st.number_input("😴 Sleep (hours/night)", min_value=3.0, max_value=12.0, value=defaults["sleep"], step=0.5)

with col3:
    occupation = st.selectbox("💼 Occupation Type", [
        "Office Work / Sedentary",
        "Retail / Service",
        "Education / Teaching",
        "Healthcare (non-clinical)",
        "Physical Labor / Construction",
        "Manufacturing / Factory",
        "Healthcare (clinical)",
        "Chemical / Mining",
        "Emergency Services"
    ], index=0)
    
    family_history = st.multiselect("👨‍👩‍👧 Family History", 
        ["Diabetes", "Heart Disease", "Cancer", "Hypertension"],
        default=defaults["family_history"]
    )


# ============ PREDICTION BUTTON ============
st.markdown("---")
if st.button("🔍 Analyze Health Risk (AI Agents + ML Models)", use_container_width=True, type="primary"):
    
    with st.spinner("🤖 Running 4-agent pipeline: SymptomParser → ContextEnricher → RiskPredictor → ActionPlanner..."):
        try:
            # Call FastAPI backend
            response = requests.post(
                "http://localhost:8000/predict",
                json={
                    "age": age,
                    "bmi": bmi,
                    "bp_systolic": bp_systolic,
                    "symptoms": symptoms,
                    "location": location if location else None,
                    "smoking": smoking,
                    "alcohol_weekly": alcohol_weekly,
                    "exercise_hours": exercise_hours,
                    "sleep_hours": sleep_hours,
                    "occupation": occupation,
                    "family_history": family_history
                },
                timeout=120
            )
            
            if response.status_code == 200:
                data = response.json()
                
                st.success("✅ Analysis complete!")
                st.markdown("---")
                
                # ============ ENVIRONMENTAL CONTEXT ============
                if data.get("environment"):
                    env = data["environment"]
                    st.subheader("🌍 Environmental Context")
                    
                    # Location info
                    if data.get("location_name"):
                        st.markdown(f"**📍 Location:** {data['location_name']}")
                    
                    # Environmental metrics in cards
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        aqi = env.get("aqi", 50)
                        aqi_category = env.get("aqi_category", "Unknown")
                        aqi_color = env.get("aqi_color", "⚪")
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>{aqi_color} Air Quality</h4>
                            <h2>{aqi}</h2>
                            <p>{aqi_category}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        temp = env.get("temperature_c", 20)
                        conditions = env.get("weather_conditions", "Unknown")
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>🌡️ Temperature</h4>
                            <h2>{temp}°C</h2>
                            <p>{conditions}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        humidity = env.get("humidity", 50)
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>💧 Humidity</h4>
                            <h2>{humidity}%</h2>
                            <p>Relative humidity</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                
                # ============ RISK HEATMAP ============
                st.subheader("📊 10-Year Disease Risk Predictions")
                risks = data["risks"]
                
                # Sort risks for better visualization
                sorted_risks = dict(sorted(risks.items(), key=lambda x: x[1], reverse=True))
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=list(sorted_risks.values()),
                        y=list(sorted_risks.keys()),
                        orientation='h',
                        marker=dict(
                            color=list(sorted_risks.values()),
                            colorscale='RdYlGn_r',
                            cmin=0,
                            cmax=100,
                            colorbar=dict(title="Risk %")
                        ),
                        text=[f"{v}%" for v in sorted_risks.values()],
                        textposition='auto',
                        hovertemplate='<b>%{y}</b><br>Risk: %{x}%<extra></extra>'
                    )
                ])
                
                fig.update_layout(
                    xaxis_title="Risk Probability (%)",
                    yaxis_title="Disease",
                    height=400,
                    showlegend=False,
                    xaxis=dict(range=[0, 100]),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Risk interpretation
                max_risk = max(risks.values())
                if max_risk >= 70:
                    st.error(f"⚠️ **High Risk Detected:** Your highest risk is {max_risk}%. Immediate medical consultation recommended.")
                elif max_risk >= 50:
                    st.warning(f"⚡ **Moderate-High Risk:** Your highest risk is {max_risk}%. Consider preventive screening.")
                else:
                    st.info(f"✅ **Low-Moderate Risk:** Your highest risk is {max_risk}%. Maintain healthy lifestyle habits.")
                
                st.markdown("---")
                
                # ============ ACTION PLAN ============
                st.subheader("✅ Personalized Action Plan")
                recommendations = data["recommendations"]
                
                if recommendations:
                    # Group by urgency
                    urgent_recs = [r for r in recommendations if r.get("urgency") == "immediate"]
                    high_recs = [r for r in recommendations if r.get("urgency") == "high"]
                    medium_recs = [r for r in recommendations if r.get("urgency") == "medium"]
                    low_recs = [r for r in recommendations if r.get("urgency") == "low"]
                    
                    all_recs = urgent_recs + high_recs + medium_recs + low_recs
                    
                    for i, rec in enumerate(all_recs, 1):
                        urgency = rec.get("urgency", "medium")
                        category = rec.get("category", "general")
                        
                        # Urgency badge
                        urgency_html = f'<span class="urgency-{urgency}">{urgency.upper()}</span>'
                        
                        # Category emoji
                        category_emoji = {
                            "screening": "🔬",
                            "lifestyle": "🏃",
                            "environment": "🌍",
                            "medical_followup": "🏥"
                        }.get(category, "📋")
                        
                        st.markdown(f"""
                        **{i}. {category_emoji} {rec.get('action')}** {urgency_html}
                        
                        *{rec.get('reason')}*
                        """, unsafe_allow_html=True)
                        st.markdown("")
                else:
                    st.info("No specific recommendations generated. Consult with a healthcare provider for personalized advice.")
                
                st.markdown("---")
                
                # ============ ADDITIONAL INSIGHTS ============
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🧬 Parsed Symptoms")
                    parsed = data.get("parsed_symptoms", {})
                    
                    if not parsed:
                        st.error("⚠️ Symptom parsing failed - check API key")
                    else:
                        active_symptoms = {k: v for k, v in parsed.items() if v == 1}
                        
                        if active_symptoms:
                            st.success(f"✅ Detected {len(active_symptoms)} symptoms:")
                            for symptom, value in active_symptoms.items():
                                st.markdown(f"- **{symptom.replace('_', ' ').title()}**")
                        else:
                            st.info("ℹ️ No significant symptoms detected from your description")
                        
                        # Show all symptoms with values for debugging
                        with st.expander("🔍 Debug: All Symptom Values"):
                            for symptom, value in parsed.items():
                                emoji = "✅" if value == 1 else "❌"
                                st.text(f"{emoji} {symptom}: {value}")
                
                with col2:
                    st.subheader("📋 Input Summary")
                    lifestyle = data.get("lifestyle", {})
                    st.markdown(f"""
                    - **Age:** {age} years
                    - **BMI:** {bmi} kg/m²
                    - **BP:** {bp_systolic} mmHg
                    - **Smoking:** {smoking}
                    - **Exercise:** {exercise_hours} hrs/week
                    - **Occupation:** {occupation}
                    - **Family History:** {', '.join(family_history) if family_history else 'None'}
                    """)
                
                # Expandable raw JSON
                with st.expander("🔧 Raw API Response (for developers)"):
                    st.json(data)
                
            else:
                st.error(f"❌ API error: {response.status_code} - {response.text}")
        
        except requests.exceptions.ConnectionError:
            st.error("❌ **Cannot connect to backend.**\n\nMake sure FastAPI is running:\n``````")
        except requests.exceptions.Timeout:
            st.error("⏱️ Request timeout. The analysis is taking longer than expected. Try again.")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")


# ============ FOOTER ============
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><strong>Predictive Health Guardian v2.0</strong></p>
    <p>Tech Stack: LangGraph + LangChain + FastAPI + Streamlit + scikit-learn + Open-Meteo API</p>
    <p>22 Features | 5 ML Models | 4 AI Agents | Real-time Environmental Data</p>
    <p style='font-size: 0.8em; margin-top: 10px;'>⚠️ Disclaimer: This is an AI-powered prediction tool for educational purposes. 
    Not a substitute for professional medical advice. Consult healthcare providers for medical decisions.</p>
</div>
""", unsafe_allow_html=True)
