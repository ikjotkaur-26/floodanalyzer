"""
generate_dataset.py
--------------------
This script CREATES a synthetic (simulated) historical flood dataset for
Indian localities. It is used only because a ready-made, clean, labeled
flood dataset covering many Indian states is not freely available in one
place. The values are generated using realistic ranges and simple physical
logic (e.g. more rainfall + high river level + low distance from river +
low elevation => higher chance of flood), so the dataset "behaves" like a
real one and is good enough for learning ML concepts.

IMPORTANT (tell this to your viva examiner too):
This is SIMULATED data created for learning purposes. For a real-world /
production system you should replace this with actual historical data from
sources such as:
  - India Meteorological Department (IMD)              -> rainfall data
  - Central Water Commission (CWC)                      -> river water levels
  - National Remote Sensing Centre (NRSC) / Bhuvan       -> flood-affected areas
  - India-WRIS (Water Resources Information System)      -> river/basin data
  - NDMA / State Disaster Management Authority reports   -> past flood events
  - Kaggle "India Flood Inventory" / "Flood Prediction" datasets

Run:
    python src/generate_dataset.py
This creates data/flood_data.csv
"""

import numpy as np
import pandas as pd

# Fix the random seed so the dataset is the same every time we run this script
np.random.seed(42)

# A small but realistic list of (State, District, Locality, Nearby River,
# approximate Latitude, approximate Longitude, approximate Elevation in m,
# base_flood_risk) picked from places in India that are actually known to be
# flood-prone or river-adjacent. Elevation and coordinates are approximate.
LOCATIONS = [
    ("Assam", "Dibrugarh", "Dibrugarh Town", "Brahmaputra", 27.48, 94.90, 108, "high"),
    ("Assam", "Barpeta", "Barpeta Town", "Brahmaputra", 26.32, 91.00, 45, "high"),
    ("Assam", "Morigaon", "Morigaon Town", "Brahmaputra", 26.25, 92.34, 50, "high"),
    ("Bihar", "Patna", "Patna City", "Ganga", 25.61, 85.14, 53, "high"),
    ("Bihar", "Darbhanga", "Darbhanga Town", "Bagmati", 26.15, 85.90, 47, "high"),
    ("Bihar", "Muzaffarpur", "Muzaffarpur City", "Budhi Gandak", 26.12, 85.39, 52, "high"),
    ("Uttar Pradesh", "Varanasi", "Varanasi City", "Ganga", 25.32, 82.97, 80, "medium"),
    ("Uttar Pradesh", "Prayagraj", "Prayagraj City", "Ganga-Yamuna", 25.44, 81.84, 98, "medium"),
    ("Uttar Pradesh", "Gorakhpur", "Gorakhpur City", "Rapti", 26.76, 83.37, 77, "high"),
    ("West Bengal", "Malda", "Malda Town", "Ganga", 25.00, 88.14, 27, "high"),
    ("West Bengal", "Murshidabad", "Berhampore", "Bhagirathi", 24.10, 88.25, 18, "high"),
    ("West Bengal", "Howrah", "Howrah City", "Hooghly", 22.59, 88.31, 9, "medium"),
    ("Kerala", "Alappuzha", "Alappuzha Town", "Pamba", 9.49, 76.33, 2, "high"),
    ("Kerala", "Wayanad", "Kalpetta", "Kabini", 11.60, 76.08, 780, "high"),
    ("Kerala", "Ernakulam", "Kochi", "Periyar", 9.93, 76.26, 3, "medium"),
    ("Maharashtra", "Kolhapur", "Kolhapur City", "Panchganga", 16.70, 74.24, 546, "high"),
    ("Maharashtra", "Sangli", "Sangli City", "Krishna", 16.85, 74.57, 549, "high"),
    ("Maharashtra", "Mumbai Suburban", "Kurla", "Mithi", 19.07, 72.88, 8, "medium"),
    ("Odisha", "Cuttack", "Cuttack City", "Mahanadi", 20.46, 85.88, 34, "high"),
    ("Odisha", "Puri", "Puri Town", "Bay of Bengal Coast", 19.80, 85.83, 5, "medium"),
    ("Andhra Pradesh", "East Godavari", "Rajahmundry", "Godavari", 17.00, 81.78, 41, "high"),
    ("Andhra Pradesh", "Vijayawada Urban", "Vijayawada", "Krishna", 16.51, 80.65, 22, "medium"),
    ("Telangana", "Bhadradri Kothagudem", "Bhadrachalam", "Godavari", 17.67, 80.89, 55, "high"),
    ("Karnataka", "Belagavi", "Belagavi City", "Krishna", 15.85, 74.50, 751, "medium"),
    ("Karnataka", "Raichur", "Raichur Town", "Krishna-Tungabhadra", 16.20, 77.35, 407, "medium"),
    ("Assam", "Jorhat", "Jorhat Town", "Brahmaputra", 26.75, 94.22, 116, "medium"),
    ("Punjab", "Ferozepur", "Ferozepur City", "Sutlej", 30.92, 74.61, 179, "medium"),
    ("Haryana", "Yamunanagar", "Yamunanagar City", "Yamuna", 30.13, 77.28, 254, "medium"),
    ("Himachal Pradesh", "Kullu", "Kullu Town", "Beas", 31.96, 77.11, 1220, "medium"),
    ("Uttarakhand", "Haridwar", "Haridwar City", "Ganga", 29.95, 78.16, 314, "medium"),
    ("Tamil Nadu", "Chennai", "Chennai City", "Adyar", 13.08, 80.27, 6, "medium"),
    ("Tamil Nadu", "Cuddalore", "Cuddalore Town", "Gadilam", 11.75, 79.75, 5, "medium"),
    ("Gujarat", "Surat", "Surat City", "Tapi", 21.17, 72.83, 13, "medium"),
    ("Madhya Pradesh", "Hoshangabad", "Narmadapuram", "Narmada", 22.75, 77.72, 297, "low"),
    ("Rajasthan", "Kota", "Kota City", "Chambal", 25.21, 75.86, 271, "low"),
    ("Delhi", "South Delhi", "Okhla", "Yamuna", 28.53, 77.29, 210, "medium"),
    ("Jharkhand", "Sahebganj", "Sahebganj Town", "Ganga", 25.25, 87.65, 34, "medium"),
    ("Chhattisgarh", "Bilaspur", "Bilaspur City", "Arpa", 22.09, 82.15, 264, "low"),
    ("Goa", "North Goa", "Panaji", "Mandovi", 15.49, 73.83, 3, "medium"),
    ("Manipur", "Imphal West", "Imphal City", "Imphal River", 24.82, 93.94, 786, "medium"),
]

# base_flood_risk -> underlying probability multiplier used only to make the
# simulation more realistic (real areas with a known flood history get a
# slightly higher baseline chance of "Flood Occurred = 1" in our simulation)
RISK_BASE = {"low": 0.05, "medium": 0.15, "high": 0.30}

N_ROWS = 3000  # total simulated historical records (multiple years/events per location)

rows = []
for _ in range(N_ROWS):
    state, district, locality, river, lat, lon, elevation, risk_tag = LOCATIONS[
        np.random.randint(0, len(LOCATIONS))
    ]

    # Small random jitter so repeated picks of the same locality are not
    # perfectly identical (simulates different years / observation points)
    lat_j = round(lat + np.random.uniform(-0.05, 0.05), 4)
    lon_j = round(lon + np.random.uniform(-0.05, 0.05), 4)
    elevation_j = max(1, round(elevation + np.random.uniform(-5, 5), 1))

    # Distance from river: flood-prone high-risk locations tend to be closer
    if risk_tag == "high":
        distance_from_river = round(np.random.uniform(0.1, 5), 2)
    elif risk_tag == "medium":
        distance_from_river = round(np.random.uniform(1, 12), 2)
    else:
        distance_from_river = round(np.random.uniform(3, 25), 2)

    # Season effect: monsoon months (June-September) get higher rainfall
    month = np.random.randint(1, 13)
    is_monsoon = month in (6, 7, 8, 9)

    if is_monsoon:
        rainfall = round(np.random.gamma(shape=4.0, scale=45), 1)   # heavier tail
    else:
        rainfall = round(np.random.gamma(shape=2.0, scale=15), 1)

    rainfall = min(rainfall, 600)  # cap unrealistic extreme values

    # River water level tends to rise with rainfall + is naturally higher
    # for locations already tagged higher risk (bigger rivers/lower basins)
    base_level = {"low": 2.5, "medium": 4.0, "high": 5.5}[risk_tag]
    river_level = round(
        base_level + rainfall / 120 + np.random.normal(0, 0.6), 2
    )
    river_level = max(0.5, river_level)

    temperature = round(np.random.normal(27 if is_monsoon else 24, 4), 1)
    humidity = round(np.clip(np.random.normal(80 if is_monsoon else 55, 10), 20, 100), 1)

    previous_flood_occurrence = np.random.choice(
        [0, 1], p=[1 - RISK_BASE[risk_tag] * 2, RISK_BASE[risk_tag] * 2]
    )

    # ---- Simple physical/logical scoring used ONLY to decide the label ----
    # This is not a real physical model - it is a reasonable simulation so
    # that the ML models have real, learnable patterns in the data.
    score = 0.0
    score += (rainfall / 600) * 0.35                # heavier rain -> more risk
    score += (river_level / 10) * 0.25              # higher river level -> more risk
    score += max(0, (10 - distance_from_river) / 10) * 0.20  # closer to river -> more risk
    score += max(0, (300 - elevation_j) / 300) * 0.10        # lower elevation -> more risk
    score += previous_flood_occurrence * 0.10                # past flood history -> more risk
    score += RISK_BASE[risk_tag]                              # location baseline risk

    # convert score into a probability using a logistic-like squashing,
    # then add a little random noise so the data is not perfectly separable
    prob = 1 / (1 + np.exp(-8 * (score - 0.55)))
    prob = np.clip(prob + np.random.normal(0, 0.05), 0, 1)

    flood_occurred = np.random.binomial(1, prob)

    rows.append(
        {
            "State": state,
            "District": district,
            "Locality": locality,
            "Latitude": lat_j,
            "Longitude": lon_j,
            "Nearby_River": river,
            "Distance_from_River_km": distance_from_river,
            "Rainfall_mm": rainfall,
            "River_Water_Level_m": river_level,
            "Temperature_C": temperature,
            "Humidity_percent": humidity,
            "Elevation_m": elevation_j,
            "Previous_Flood_Occurrence": previous_flood_occurrence,
            "Flood_Occurred": flood_occurred,
        }
    )

df = pd.DataFrame(rows)

# Inject a small % of missing values on purpose so students practice
# handling missing data (this mimics real-world messy data)
for col in ["Rainfall_mm", "Humidity_percent", "River_Water_Level_m"]:
    missing_idx = df.sample(frac=0.02, random_state=1).index
    df.loc[missing_idx, col] = np.nan

df.to_csv("data/flood_data.csv", index=False)
print(f"Dataset created: data/flood_data.csv  ({len(df)} rows, {df.shape[1]} columns)")
print(df["Flood_Occurred"].value_counts(normalize=True).rename("proportion"))
