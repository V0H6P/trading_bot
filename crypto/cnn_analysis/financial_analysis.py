from image_generation import image_gen, sql_to_df_between_2_date_OHLCVT
import joblib
import pandas as pd

df = sql_to_df_between_2_date_OHLCVT("2026-01-10 01:00:00", "2026-02-10 00:00:00")
scaler = joblib.load("Weights/scaler.joblib")

images, raw = image_gen(df.copy(), train=False, scaler=scaler)
print(images.head())
print(raw.head())
print(len(images), len(raw))
