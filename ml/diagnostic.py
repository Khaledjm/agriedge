from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
dossier = Path(__file__).parent / "data" / "multisector" / "02_processed_data" / "preprocessed"

for z in [1, 2, 3, 4, 5]:
    df = pd.read_csv(dossier / f"dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
    df = df.sort_values("ts").set_index("ts")
    df["std_6h"] = df["soil_moisture"].rolling("6h").std()
    df["fige_6h"] = (df["std_6h"].fillna(0) == 0).astype(int)
    df["a_0"] = (df["soil_moisture"] <= 0.5).astype(int)
    df["a_100"] = (df["soil_moisture"] >= 99.5).astype(int)
    df["err_pers"] = (df["target_point_24h"] - df["soil_moisture"]).abs()

    mois = df.groupby(df.index.to_period("M")).agg(
        lignes=("soil_moisture", "size"),
        humidite_moy=("soil_moisture", "mean"),
        ecart_type=("soil_moisture", "std"),
        part_figee=("fige_6h", "mean"),
        part_a_0=("a_0", "mean"),
        part_a_100=("a_100", "mean"),
        mae_persistance=("err_pers", "mean"),
    ).round(2)
    print(f"\n=== Zone {z}")
    print(mois.to_string())