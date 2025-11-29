from agents import health_agents

# Test symptom parsing directly
result = health_agents.predict(
    age=45,
    bmi=28.0,
    bp_systolic=140,
    symptoms="Chest pain, shortness of breath, fatigue, headaches",
    location="New York"
)

print("\n📋 PARSED SYMPTOMS:")
print("-" * 50)
for symptom, value in result["parsed_symptoms"].items():
    emoji = "✅" if value == 1 else "❌"
    print(f"{emoji} {symptom.replace('_', ' ').title()}: {value}")

print(f"\n🎯 RISK SCORES:")
print("-" * 50)
for disease, risk in result["risks"].items():
    print(f"{disease}: {risk}%")
