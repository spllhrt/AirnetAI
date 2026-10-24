import os
import json
import joblib
import pandas as pd
import requests
from flask import Flask, request, jsonify
from geopy.distance import geodesic

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load ML model once at startup (not per-request)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "pollution_source_model.pkl")
model = joblib.load(model_path)


def get_osm_features(lat, lon, radius=1000):
    query = f"""
    [out:json];
    (
      way["highway"](around:{radius},{lat},{lon});
      way["landuse"="industrial"](around:{radius},{lat},{lon});
      way["landuse"="residential"](around:{radius},{lat},{lon});
    );
    out center;
    """
    response = requests.post(
        "http://overpass-api.de/api/interpreter",
        data={"data": query},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["elements"]


def nearest_distance(lat, lon, elements, keyword):
    distances = []
    for el in elements:
        if "tags" in el and keyword in el["tags"].values():
            center = el.get("center")
            if center:
                dist = geodesic((lat, lon), (center["lat"], center["lon"])).meters
                distances.append(dist)
    return min(distances) if distances else 10000  # large default if not found


@app.route("/classify", methods=["POST"])
def classify():
    data = request.get_json(force=True)

    lat = data.get("lat")
    lon = data.get("lon")
    pollutants = data.get("pollutants", {})

    if lat is None or lon is None or not pollutants:
        return jsonify({"error": "Missing lat, lon, or pollutants"}), 400

    try:
        osm_data = get_osm_features(lat, lon)
    except Exception as e:
        return jsonify({"error": f"OSM fetch failed: {str(e)}"}), 502

    distances = {
        "road": nearest_distance(lat, lon, osm_data, "residential"),
        "industrial": nearest_distance(lat, lon, osm_data, "industrial"),
        "residential": nearest_distance(lat, lon, osm_data, "residential"),
    }

    feature_names = ["pm2_5", "no2", "so2", "road", "industrial", "residential"]
    X_input = pd.DataFrame(
        [[
            pollutants.get("pm2_5", 0),
            pollutants.get("no2", 0),
            pollutants.get("so2", 0),
            distances["road"],
            distances["industrial"],
            distances["residential"],
        ]],
        columns=feature_names,
    )

    result = model.predict(X_input)[0]
    return jsonify({"source": result})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
