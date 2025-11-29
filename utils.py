import requests
from typing import Dict, Tuple, Optional
import os


# ============ GEOCODING ============
def geocode_location(location: str) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """
    Convert city name or ZIP code to latitude/longitude.
    Uses Open-Meteo Geocoding API (free, no key needed).
    
    Returns: (latitude, longitude, formatted_location_name) or (None, None, None)
    """
    try:
        response = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=5
        )
        response.raise_for_status()
        data = response.json()
        
        if "results" in data and len(data["results"]) > 0:
            result = data["results"][0]
            lat = result["latitude"]
            lon = result["longitude"]
            name = f"{result['name']}, {result.get('admin1', '')} {result.get('country', '')}"
            return lat, lon, name.strip()
        else:
            return None, None, None
            
    except Exception as e:
        print(f"Geocoding error: {str(e)}")
        return None, None, None


# ============ WEATHER DATA ============
def get_weather_data(lat: float, lon: float) -> Dict:
    """
    Fetch current weather data for given coordinates.
    Uses Open-Meteo Weather API (free, no key needed).
    
    Returns dict with: temperature_c, humidity, conditions
    """
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code",
                "temperature_unit": "celsius",
                "timezone": "auto"
            },
            timeout=5
        )
        response.raise_for_status()
        data = response.json()
        
        current = data["current"]
        
        # Weather code mapping (simplified)
        weather_code = current.get("weather_code", 0)
        conditions = {
            0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Foggy", 48: "Foggy", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
            61: "Light rain", 63: "Rain", 65: "Heavy rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow",
            80: "Rain showers", 95: "Thunderstorm", 96: "Thunderstorm with hail"
        }.get(weather_code, "Unknown")
        
        return {
            "temperature_c": round(current["temperature_2m"], 1),
            "humidity": round(current["relative_humidity_2m"], 1),
            "conditions": conditions,
            "weather_code": weather_code
        }
        
    except Exception as e:
        print(f"Weather API error: {str(e)}")
        return {
            "temperature_c": 20.0,
            "humidity": 50.0,
            "conditions": "Unknown",
            "weather_code": 0
        }


# ============ AIR QUALITY INDEX (AQI) ============
def get_aqi_data(lat: float, lon: float) -> Dict:
    """
    Fetch Air Quality Index (AQI) for given coordinates.
    Uses Open-Meteo Air Quality API (free, no key needed).
    
    Returns dict with: aqi (0-500), pm2_5, pm10, category
    """
    try:
        response = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "pm10,pm2_5,us_aqi",
                "timezone": "auto"
            },
            timeout=5
        )
        response.raise_for_status()
        data = response.json()
        
        current = data["current"]
        
        # US AQI scale
        aqi_value = current.get("us_aqi", 50)
        
        # AQI category
        if aqi_value <= 50:
            category = "Good"
            color = "🟢"
        elif aqi_value <= 100:
            category = "Moderate"
            color = "🟡"
        elif aqi_value <= 150:
            category = "Unhealthy for Sensitive Groups"
            color = "🟠"
        elif aqi_value <= 200:
            category = "Unhealthy"
            color = "🔴"
        elif aqi_value <= 300:
            category = "Very Unhealthy"
            color = "🟣"
        else:
            category = "Hazardous"
            color = "🟤"
        
        return {
            "aqi": int(aqi_value),
            "pm2_5": round(current.get("pm2_5", 0), 1),
            "pm10": round(current.get("pm10", 0), 1),
            "category": category,
            "color": color
        }
        
    except Exception as e:
        print(f"AQI API error: {str(e)}")
        return {
            "aqi": 50,
            "pm2_5": 10.0,
            "pm10": 20.0,
            "category": "Good",
            "color": "🟢"
        }


# ============ COMBINED ENVIRONMENTAL DATA ============
def get_environmental_data(location: str) -> Dict:
    """
    One-stop function to get all environmental data.
    
    Args:
        location: City name or ZIP code
    
    Returns:
        Dict with lat, lon, location_name, weather, aqi, error
    """
    result = {
        "latitude": None,
        "longitude": None,
        "location_name": None,
        "weather": None,
        "aqi": None,
        "error": None
    }
    
    # Step 1: Geocode
    lat, lon, location_name = geocode_location(location)
    
    if lat is None or lon is None:
        result["error"] = f"Could not find location: {location}"
        # Return defaults for US center
        lat, lon = 37.0902, -95.7129  # Geographic center of USA
        location_name = "United States (default)"
    
    result["latitude"] = lat
    result["longitude"] = lon
    result["location_name"] = location_name
    
    # Step 2: Get weather
    result["weather"] = get_weather_data(lat, lon)
    
    # Step 3: Get AQI
    result["aqi"] = get_aqi_data(lat, lon)
    
    return result


# ============ OCCUPATION RISK MAPPING ============
OCCUPATION_RISK_MAP = {
    "Office Work / Sedentary": 0,  # low
    "Retail / Service": 0,         # low
    "Education / Teaching": 0,     # low
    "Healthcare (non-clinical)": 1,  # moderate
    "Physical Labor / Construction": 1,  # moderate
    "Manufacturing / Factory": 1,    # moderate
    "Healthcare (clinical)": 2,      # high
    "Chemical / Mining": 2,          # high
    "Emergency Services": 2          # high
}

def get_occupation_risk(occupation: str) -> int:
    """Convert occupation string to risk level (0=low, 1=moderate, 2=high)."""
    return OCCUPATION_RISK_MAP.get(occupation, 0)


# ============ SMOKING STATUS MAPPING ============
SMOKING_MAP = {
    "Never": 0,
    "Former (quit)": 1,
    "Current Smoker": 2
}

def get_smoking_status(smoking: str) -> int:
    """Convert smoking string to numeric (0=never, 1=former, 2=current)."""
    return SMOKING_MAP.get(smoking, 0)
