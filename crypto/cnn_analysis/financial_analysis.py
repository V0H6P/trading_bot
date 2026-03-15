from image_generation import (
    image_gen,
    sql_to_df_between_2_date_OHLCVT,
    technical_indicator,  # important pour reproduire le même masque de lignes valides
)
import joblib

WINDOW = 15

# 1) Données brutes + scaler
df_raw = sql_to_df_between_2_date_OHLCVT("2026-01-10 01:00:00", "2026-02-10 00:00:00")
scaler = joblib.load("Weights/scaler.joblib")

# 2) Images (ce que tu fais déjà)
images = image_gen(df_raw.copy(), train=False, scaler=scaler)  # colonnes: matrice, label

# 3) Reproduire le même filtrage de lignes que image_gen pour récupérer les timestamps alignés
df_tmp = df_raw.copy()
timestamps = df_tmp["timestamp"].copy()   # on garde les timestamps avant technical_indicator
technical_indicator(df_tmp)               # drop timestamp + indicateurs + dropna (inplace)
valid_timestamps = timestamps.loc[df_tmp.index].reset_index(drop=True)

# 4) Mapper timestamps -> images (fenêtre glissante de 15)
images["timestamp_start"] = valid_timestamps.iloc[: len(images)].to_numpy()
images["timestamp_end"] = valid_timestamps.iloc[WINDOW - 1 : WINDOW - 1 + len(images)].to_numpy()

print("len(images) =", len(images))
print(images[["timestamp_start", "timestamp_end", "label"]].head())