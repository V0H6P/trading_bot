# Attention, j'ai crée des nouvelles tables pour avoir les bougies a d'autre intervalle de temps (15 minutes, 1h)
# Si tu veux récupérer plus de données, fais gaffe de bien mettre la bonne table dans df.to_qsl

from binance import Client
from datetime import datetime
from sqlalchemy import create_engine
import pandas as pd
from dotenv import load_dotenv
import os


# Charger les variables d'environnement
load_dotenv()

api_key = os.getenv('BINANCE_API_KEY')
api_secret = os.getenv("BINANCE_API_SECRET")

# Vérifier que les clés API sont bien chargées
if not api_key or not api_secret:
    raise ValueError("Les variables d'environnement API_KEY et API_SECRET doivent être définies dans le fichier .env")

client = Client(api_key, api_secret)
ticker = client.get_symbol_ticker(symbol="BTCUSDT") #renvoie le prix de l'indice : {'symbol': 'BTCUSDT', 'price': '112296.43000000'}

# quand on scrappe une bougie, binance nous renvoie une liste de liste ou chaque sous liste contient :

    # timestamp → début de la bougie (en millisecondes)
    # open, high, low, close → prix d’ouverture, haut, bas, fermeture
    # volume → volume de la crypto échangé
    # close_time → fin de la bougie
    # quote_asset_volume → volume en devise de cotation (ex: USDT)
    # num_trades → nombre de transactions sur la période
    # taker_buy_base → volume acheté par les takers (acheteurs au prix du marché)
    # taker_buy_quote → équivalent de ce volume en devise de cotation
    # ignore → champ sans utilité (toujours 0)

klines = client.get_historical_klines('BTCUSDT', Client.KLINE_INTERVAL_15MINUTE, start_str='01 Sept, 2023', end_str='01 Sept, 2024')
df = pd.DataFrame(klines, columns=[
    "timestamp", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "num_trades",
    "taker_buy_base", "taker_buy_quote", "ignore"])

df["timestamp"] = pd.to_datetime(df['timestamp'], unit = 'ms') #conversion en ms
df = df[["timestamp", "open", "high", "low", "close", "num_trades","volume", "taker_buy_base", "taker_buy_quote"]] #on ne garde que les données des bougies intéressantes.
df[["open", "high", "low", "close", "volume", "num_trades", "taker_buy_base", "taker_buy_quote"]] = df[["open", "high", "low", "close", "volume", "num_trades", "taker_buy_base", "taker_buy_quote"]].astype(float) #conversion en float.

# Connexion à MySQL

ENGINE_URL = "mysql+pymysql://trading_user:MotDePasseUltraSecret42!@localhost:3306/trading"

engine = create_engine(ENGINE_URL)

try:
    # Récupérer les timestamps existants dans la base de données pour éviter les doublons
    existing_timestamps = pd.read_sql(
        "SELECT DISTINCT timestamp FROM btcusdt_15min", 
        con=engine
    )
    
    if not existing_timestamps.empty:
        # Filtrer les nouvelles bougies (celles qui ne sont pas déjà dans la DB)
        df_new = df[~df['timestamp'].isin(existing_timestamps['timestamp'])]
        print(f"Bougies existantes: {len(existing_timestamps)}, Nouvelles bougies: {len(df_new)}")
    else:
        df_new = df
        print(f"Aucune bougie existante, insertion de {len(df_new)} bougies")
    
    # Insérer uniquement les nouvelles bougies
    if not df_new.empty:
        df_new.to_sql("btcusdt_15min", con=engine, if_exists="append", index=False)
        print(f"{len(df_new)} nouvelles bougies insérées avec succès")
    else:
        print("Aucune nouvelle bougie à insérer")
        
except Exception as e:
    if "doesn't exist" in str(e):
        # La table n'existe pas, on insère tout le DataFrame
        df_new = df
        print(f"Table absente, insertion de {len(df_new)} bougies")
        df_new.to_sql("btcusdt_15min", con=engine, if_exists="append", index=False)
    else :
        print("Erreur lors de la connexion ou de l'insertion : ", e)