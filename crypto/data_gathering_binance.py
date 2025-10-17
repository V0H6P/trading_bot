from binance import Client
from datetime import datetime
from sqlalchemy import create_engine
import pandas as pd

api_key = "VKdb26CSgB37MEHQDMKoGaIwWypSaQ6IDg7Q9mjDrtH62vzHVXWBQ9CigCMJ7z0l"
api_secret = "OrvJWBfBiJ2j9A8tctrIlahRYS8tLFobeZnLCRuUmNHg9SYG22TXu5QJd52mF0Mm"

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

klines = client.get_historical_klines('BTCUSDT', Client.KLINE_INTERVAL_1HOUR, start_str='1 Jan, 2024')
df = pd.DataFrame(klines, columns=[
    "timestamp", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "num_trades",
    "taker_buy_base", "taker_buy_quote", "ignore"
])

df["timestamp"] = pd.to_datetime(df['timestamp'], unit = 'ms') #conversion en ms
df = df[["timestamp", "open", "high", "low", "close", "volume"]] #on ne garde que les données des bougies intéressantes.
df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float) #conversion en float.

# Connexion à MySQL
engine = create_engine("mysql+pymysql://root:R5&DZag9T#@localhost:3306/crypto_db")
df["symbol"] = "BTCUSDT"
try:
    df.to_sql("klines", con=engine, if_exists="append", index=False)
    # Permet d'insérer le contenu de df dans la table klines de la base de donnée. con=engine : on précise qu'on utilise le moteur de sqlalchemy
    # if_exists s'occupe de gérer la présence de données dans la table : fail : oblige la table à être vide : renvoie une erreur sinon, append : "ecrit a la suite", replace : efface et écrit par dessus.
    #  index : true : rajoute une colonne d'index. False ici car la table gère automatique l'index.
except Exception as e:
    print("erreur lors de la connexion : ",e)