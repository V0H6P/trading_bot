import requests
from datetime import datetime, timedelta, timezone


BASE_URL = "https://api.binance.com" # Pour Binance global, plus tard, il faudra modifier pour faire une identification api
KLINES_ENDPOINT = "/api/v3/klines"

def get_klines(symbol:str='BTCUSDT', interval:str="15m", limit:int=54): # limit = 54 car certains indicateur nécessite beaucoup de ligne pour être calculé, et un test empirique montre qu'il faut 54 lignes pour générer la première image
    """Récupère les 'limit' (doit être inférieur à 1000) dernières klines pour le symbol et l'interval donnée
    Indique automatiquement le paramètre endTime dans la requête pour ne récupérer que les bougies pleines.
    """
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit
    }

    # --- EndTime pour assurer de récupérer des bougies closes. ---
    # 1. Obtenir l'heure actuelle (de préférence en UTC pour éviter les problèmes de fuseau horaire)
    now_utc = datetime.now(timezone.utc)
    # 2. Calculer le début du quart d'heure actuel
    #    On utilise la division entière (//) pour trouver le "bloc" de 15 minutes.
    start_of_quarter = now_utc.replace(
        minute=(now_utc.minute // 15) * 15,
        second=0,
        microsecond=0
    )
    # 3. Soustraire 1 milliseconde pour obtenir le 'endTime'
    end_time_dt = start_of_quarter - timedelta(milliseconds=1)
    # 4. Convertir en timestamp entier en millisecondes pour l'API Binance
    end_time_ms = int(end_time_dt.timestamp() * 1000)
    # Ajouter le paramètre endTime à la requête
    params['endTime'] = end_time_ms
    # --- FIN EndTime ---


    url = BASE_URL + KLINES_ENDPOINT
    resp = requests.get(url, params = params, timeout=10)
    resp.raise_for_status()

    raw_klines = resp.json()

    klines = []
    for k in raw_klines:
        open_time_ms = k[0]
        open_time = datetime.fromtimestamp(open_time_ms/1000)

        kline = {
            "timestamp" : open_time_ms, #nécessaire pour utiliser les fonction image_gen sur la sortie de get_klines
            "open_time" : open_time,
            "open" : float(k[1]),
            "high" : float(k[2]),
            "low" : float(k[3]),
            "close" : float(k[4]),
            "volume" : float(k[5]),
            "close_time" : datetime.fromtimestamp(k[6]/1000)
        }
        klines.append(kline)
    
    return klines


if __name__ == "__main__":
    data = get_klines()
    print(len(data))
    for c in data:
        print(c['open_time'], c['close_time'], c['open'], c['high'], c['low'], c['close'], c['volume'])