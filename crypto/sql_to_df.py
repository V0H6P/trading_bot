import pandas as pd
from sqlalchemy import create_engine
import torch


ENGINE_URL = "mysql+pymysql://trading_user:MotDePasseUltraSecret42!@localhost:3306/trading"
engine = create_engine(ENGINE_URL)

# Nouvelle fonction pour lire les prix d'ouverture par ordre croissant du temps
# en donnant un temps de départ et un nombre de points
def read_open(start_time, nb_of_points=100):
    query = f"select id, open, timestamp from BTCUSDT where timestamp >= '{start_time}' and timestamp < DATE_ADD('{start_time}', INTERVAL {nb_of_points} MINUTE) order by timestamp limit {nb_of_points};"
    return pd.read_sql(query, con=engine)

print(read_open("2023-11-21 00:00:00", 10))