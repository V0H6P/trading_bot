import time
import hmac
import hashlib
import requests
from urllib.parse import urlencode

API_KEY = "ya4ljROqmNxrXUeXf2NRPPu3lCFVNGBBR0N6kJQhHg2FoX3yTeox1bdNi3cDUWnf"
API_SECRET = "NAObrisOipmweyKCtCkLXMbQl4ZiKzejawYxiyvtawjvVf6vcGQs78doIyrWxcDH"

BASE_URL = "https://testnet.binance.vision"

def sign_params(params:dict) -> str:
    """
    Signe les paramètres avec HMAC-SHA256 en utilisant API_SECRET
    """
    query_string = urlencode(params)
    signature = hmac.new(
        API_SECRET.encode("utf-8"),
        query_string.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()
    return signature

def place_market_order(symbol:str, side:str, quantity:float):
    """
    Envoie un ordre market BUY ou SELL sur le spot testnet.
    side: 'BUY' ou 'SELL'
    quantity: quantité en base asset (exemple : 0.001 BTC pour BTCUSDT)
    """
    endpoint = "/api/v3/order"
    url = BASE_URL + endpoint

    params = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "quantity": quantity,
        "timestamp": int(time.time() * 1000)
    }

    # Signature
    params["signature"] = sign_params(params)

    headers = {
        "X-MBX-APIKEY" : API_KEY
    }

    resp = requests.post(url, headers=headers, params=params, timeout=10)
    print(resp.status_code, resp.text)
    resp.raise_for_status()
    return resp.json()


def get_account_balance():
    """
    Récupère les soldes du compte sur le testnet et les affiche.
    """
    endpoint = "/api/v3/account"
    url = BASE_URL + endpoint

    params = {
        "timestamp": int(time.time() * 1000)
    }

    # La signature est requise pour cet endpoint
    params["signature"] = sign_params(params)

    headers = {
        "X-MBX-APIKEY" : API_KEY
    }

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
        resp.raise_for_status() # Lève une exception si la requête échoue
        
        data = resp.json()
        print("\n--- Soldes du compte Testnet ---")
        
        # La réponse contient une liste de toutes les cryptos de votre portefeuille
        balances = data.get('balances', [])
        
        for asset in balances:
            if asset['asset'] == 'BTC' or asset['asset'] == 'USDT':
                # On affiche uniquement les soldes non nuls
                if float(asset['free']) > 0 or float(asset['locked']) > 0:
                    print(f"- {asset['asset']}: Libre: {asset['free']}, Bloqué: {asset['locked']}")
        
        print("--------------------------------\n")
        return data

    except requests.exceptions.HTTPError as err:
        print(f"Erreur lors de la récupération du solde : {err}")
        print(f"Réponse du serveur : {err.response.text}")
        return None

if __name__ == '__main__':

    get_account_balance()

    decision = "BUY" # Il faudra remplacer par get_klines puis cnn(klines)
    if decision in ('BUY', 'SELL'):
        order = place_market_order(symbol="BTCUSDT", side=decision, quantity=0.001)
        print('order')
        get_account_balance()
    else :
        print("Pas d'ordre à placer (HOLD)")

    