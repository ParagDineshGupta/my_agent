"""
Weather MCP server.
- Data comes from Open-Meteo (free, no API key).
- Tools are written as LangChain tools, then exposed over MCP.
"""
import requests
from langchain_core.tools import tool
from langchain_mcp_adapters.tools import to_fastmcp
from mcp.server.fastmcp import FastMCP

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


# ---------- helpers (call the free API) ----------
def _locate(city: str) -> dict:
    r = requests.get(GEO_URL, params={"name": city, "count": 1}, timeout=10)
    r.raise_for_status()
    results = r.json().get("results")
    if not results:
        raise ValueError(f"City not found: {city}")
    return results[0]


def _weather(lat: float, lon: float, days: int = 1) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,wind_speed_10m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": days,
        "timezone": "auto",
    }
    r = requests.get(WEATHER_URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


# ---------- tools (LangChain @tool) ----------
@tool
def get_current_weather(city: str) -> str:
    """Get the current temperature (°C), wind speed (km/h) and rain (mm) for a city."""
    place = _locate(city)
    cur = _weather(place["latitude"], place["longitude"])["current"]
    return (
        f"{place['name']}, {place.get('country', '')}: "
        f"{cur['temperature_2m']}°C, wind {cur['wind_speed_10m']} km/h, "
        f"rain {cur['precipitation']} mm"
    )


@tool
def get_forecast(city: str, days: int = 3) -> str:
    """Get a daily min/max temperature and rain forecast for a city (1-7 days)."""
    days = max(1, min(days, 7))
    place = _locate(city)
    d = _weather(place["latitude"], place["longitude"], days)["daily"]
    lines = [
        f"{d['time'][i]}: {d['temperature_2m_min'][i]}°C to "
        f"{d['temperature_2m_max'][i]}°C, rain {d['precipitation_sum'][i]} mm"
        for i in range(len(d["time"]))
    ]
    return f"Forecast for {place['name']}:\n" + "\n".join(lines)


@tool
def compare_cities(city_a: str, city_b: str) -> str:
    """Compare current temperature of two cities and say which is warmer."""
    temps = {}
    for c in (city_a, city_b):
        p = _locate(c)
        temps[p["name"]] = _weather(p["latitude"], p["longitude"])["current"]["temperature_2m"]
    (n1, t1), (n2, t2) = temps.items()
    if t1 == t2:
        return f"{n1} and {n2} are both {t1}°C right now."
    warmer, cooler = (n1, n2) if t1 > t2 else (n2, n1)
    return f"{n1}: {t1}°C | {n2}: {t2}°C. {warmer} is warmer by {abs(t1 - t2):.1f}°C than {cooler}."


@tool
def clothing_advice(city: str) -> str:
    """Suggest what to wear in a city based on its current weather."""
    place = _locate(city)
    cur = _weather(place["latitude"], place["longitude"])["current"]
    temp, rain = cur["temperature_2m"], cur["precipitation"]

    if temp < 10:
        advice = "Wear a warm jacket."
    elif temp < 20:
        advice = "A light jacket or sweater is enough."
    elif temp < 30:
        advice = "T-shirt weather."
    else:
        advice = "It's hot: light clothes, sunscreen and water."
    if rain > 0:
        advice += " Take an umbrella."
    return f"{place['name']} ({temp}°C): {advice}"


# ---------- MCP server ----------
mcp = FastMCP("Weather") # create a FastMCP server with the name "Weather"

langchain_tools = [get_current_weather, get_forecast, compare_cities, clothing_advice]

# to_fastmcp(): converts a LangChain tool into an MCP tool object (adapter docs).
mcp = FastMCP("Weather", tools=[to_fastmcp(t) for t in langchain_tools])

# __name__: the built-in attribute that holds a function’s name.
if __name__ == "__main__":
    mcp.run(transport="stdio") # streamable_http, stdio, or uvicorn (for FastAPI). Use stdio for local testing.
