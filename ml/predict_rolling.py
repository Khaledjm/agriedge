from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

pd.set_option("display.width", 200)
dossier = Path(__file__).parent / "data" / "multisector" / "02_processed_data" / "preprocessed"
CIBLE = "target_point_24h"
FEATURES = ["soil_moisture", "soil_temperature_0-7cm", "soil_temperature_7-18cm",
            "weather_temp", "weather_humidity", "weather_rain", "weather_radiation",
            "weather_wind_speed", "water_vol_past_4h", "irrigation_duration_minutes",
            "hour_sin", "hour_cos"]   # exclus : ec, ph, month, water_vol_to_24h, real_moisture_delta, target_mean_24h
ZONES = [1, 2, 4, 5]                  # zone 3 écartée : trop petite, saturée, pH aberrant

def mae(y, p):
    return mean_absolute_error(y, p)

lignes = []
for z in ZONES:
    df = pd.read_csv(dossier / f"dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    s = df.set_index("ts")["soil_moisture"]
    df["fige"] = (s.rolling("6h").std().fillna(0) == 0).astype(int).values
    df["a_0"] = (df["soil_moisture"] <= 0.5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df = df.dropna(subset=FEATURES + [CIBLE])
    df["mois"] = df["ts"].dt.to_period("M")

    m = df.groupby("mois").agg(n=("soil_moisture", "size"), sd=("soil_moisture", "std"),
                               fige=("fige", "mean"), zero=("a_0", "mean"))
    actifs = list(m[(m["n"] >= 200) & (m["sd"] >= 4) & (m["fige"] <= 0.2) & (m["zero"] < 0.05)].index)
    print(f"Zone {z} : mois actifs = {[str(x) for x in actifs]}")
    actif = df[df["mois"].isin(actifs)]

    for i in range(2, len(actifs)):
        test = actif[actif["mois"] == actifs[i]]
        train = actif[actif["ts"] < test["ts"].min() - pd.Timedelta(hours=24)]
        if len(train) < 300 or len(test) < 100:
            continue
        y = test[CIBLE]
        d_train = train[CIBLE] - train["soil_moisture"]

        pers = mae(y, test["soil_moisture"])
        pers_b = mae(y, test["soil_moisture"] + d_train.mean())
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(train[FEATURES], d_train)
        m_ridge = mae(y, test["soil_moisture"] + ridge.predict(test[FEATURES]))
        rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=30,
                                   n_jobs=-1, random_state=42).fit(train[FEATURES], d_train)
        m_rf = mae(y, test["soil_moisture"] + rf.predict(test[FEATURES]))
        lignes.append((z, str(actifs[i]), len(test), pers, pers_b, m_ridge, m_rf))

res = pd.DataFrame(lignes, columns=["zone", "mois_test", "n_test",
                                    "persistance", "pers_biais", "ridge", "rf"]).round(2)
print("\n=== Résultats par mois de test (MAE en points d'humidité)")
print(res.to_string(index=False))
print("\n=== Moyenne par zone")
print(res.groupby("zone")[["persistance", "pers_biais", "ridge", "rf"]].mean().round(2))
print("\n=== Mois où le modèle bat la persistance corrigée du biais")
for nom in ["ridge", "rf"]:
    print(f"{nom}: {(res[nom] < res['pers_biais']).sum()} sur {len(res)}")