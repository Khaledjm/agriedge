from pathlib import Path
import pandas as pd

dossier = Path(__file__).parent / "data" / "multisector"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

for f in sorted(dossier.rglob("*")):
    if f.suffix.lower() not in {".csv", ".parquet", ".xlsx"}:
        continue
    taille = f.stat().st_size / 1e6
    print(f"\n=== {f.relative_to(dossier)}  ({taille:.1f} Mo)")
    try:
        if taille > 300:
            print("Fichier volumineux : seules 5 lignes lues")
            df = pd.read_csv(f, nrows=5) if f.suffix.lower() == ".csv" else pd.read_parquet(f).head(5)
        elif f.suffix.lower() == ".csv":
            df = pd.read_csv(f)
        elif f.suffix.lower() == ".parquet":
            df = pd.read_parquet(f)
        else:
            df = pd.read_excel(f)
        print("Forme :", df.shape)
        print("Colonnes :", df.columns.tolist())
        for c in df.columns:
            if "time" in c.lower() or "date" in c.lower():
                print(f"Période ({c}) :", df[c].min(), "->", df[c].max())
                break
        print(df.head(3))
    except Exception as e:
        print("Lecture impossible :", e)