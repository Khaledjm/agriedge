from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

dossier = Path(__file__).parent / "data" / "multisector" / "02_processed_data" / "preprocessed"
CIBLE = "target_point_24h"
BASE = ["soil_moisture", "soil_temperature_0-7cm", "soil_temperature_7-18cm",
        "weather_temp", "weather_humidity", "weather_rain", "weather_radiation",
        "weather_wind_speed", "water_vol_past_4h"]
FEATURES = BASE + ["hour_sin", "hour_cos"]   # ec, ph, month, water_vol_to_24h, real_moisture_delta exclus

def mae(y, p):
    return mean_absolute_error(y, p)

lignes = []
for z in [1, 2, 3, 4, 5]:
    df = pd.read_csv(dossier / f"dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df = df.dropna(subset=FEATURES + [CIBLE])

    fuite = np.allclose(df[CIBLE] - df["soil_moisture"], df["real_moisture_delta"], atol=0.05)
    print(f"\n=== Zone {z} | {len(df)} lignes | {df['ts'].min()} -> {df['ts'].max()}")
    print("real_moisture_delta == cible - humidité actuelle :", fuite)

    coupe = df["ts"].iloc[int(len(df) * 0.7)]
    train = df[df["ts"] < coupe - pd.Timedelta(hours=24)]
    test = df[df["ts"] >= coupe]
    if len(train) < 200 or len(test) < 100:
        print("Trop peu de lignes pour évaluer cette zone")
        continue

    y = test[CIBLE]
    pers = mae(y, test["soil_moisture"])
    moy = mae(y, np.full(len(test), train[CIBLE].mean()))

    d_train = train[CIBLE] - train["soil_moisture"]
    ridge = Ridge().fit(train[FEATURES], d_train)
    m_ridge = mae(y, test["soil_moisture"] + ridge.predict(test[FEATURES]))

    rf = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=20,
                               n_jobs=-1, random_state=42).fit(train[FEATURES], d_train)
    m_rf = mae(y, test["soil_moisture"] + rf.predict(test[FEATURES]))

    print(f"train={len(train)} test={len(test)} | coupe={coupe}")
    print(f"MAE persistance      : {pers:.2f}")
    print(f"MAE moyenne train    : {moy:.2f}")
    print(f"MAE Ridge            : {m_ridge:.2f}")
    print(f"MAE Random Forest    : {m_rf:.2f}")
    lignes.append((z, pers, moy, m_ridge, m_rf))

print("\n=== Résumé (MAE en points d'humidité)")
res = pd.DataFrame(lignes, columns=["zone", "persistance", "moyenne", "ridge", "rf"]).round(2)
print(res.to_string(index=False))