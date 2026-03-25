import time
import hmac
import hashlib
import requests
from decimal import Decimal, ROUND_DOWN
from urllib.parse import urlencode
from dotenv import load_dotenv
import os


# Charger les variables d'environnement
load_dotenv()

API_KEY = os.getenv('BINANCE_API_KEY')
API_SECRET = os.getenv("BINANCE_API_SECRET")
BASE_URL = "https://api.binance.com"

# Vérifier que les clés API sont bien chargées
if not API_KEY or not API_SECRET:
    raise ValueError("Les variables d'environnement API_KEY et API_SECRET doivent être définies dans le fichier .env")

session = requests.Session()

def sign_params(params: dict) -> str:
    query_string = urlencode(params, doseq=True)
    return hmac.new(
        API_SECRET.encode("utf-8"),
        query_string.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

def get_exchange_info(symbol: str):
    url = BASE_URL + "/api/v3/exchangeInfo"
    r = session.get(url, params={"symbol": symbol}, timeout=10)
    r.raise_for_status()
    data = r.json()
    if not data.get("symbols"):
        raise RuntimeError(f"Symbol introuvable: {symbol}")
    return data["symbols"][0]

def parse_filters(symbol_info: dict):
    filters = {f["filterType"]: f for f in symbol_info["filters"]}
    lot = filters.get("LOT_SIZE", {})
    market_lot = filters.get("MARKET_LOT_SIZE", lot)
    min_notional = filters.get("MIN_NOTIONAL", {})
    notional = filters.get("NOTIONAL", {})
    return lot, market_lot, min_notional, notional

def floor_to_step(value: float, step: str) -> float:
    v = Decimal(str(value))
    s = Decimal(str(step))
    if s == 0 :
        return float(v)
    return float((v / s).to_integral_value(rounding=ROUND_DOWN) * s)

def validate_quantity(quantity: float, min_qty: str, max_qty: str, step_size: str):
    q = Decimal(str(quantity))
    mn = Decimal(str(min_qty))
    mx = Decimal(str(max_qty))
    st = Decimal(str(step_size))
    if st == 0:
        return # Pas de step validation si step = 0
    if q < mn or q > mx:
        raise ValueError(f"Quantity hors bornes: {quantity} (min={min_qty}, max={max_qty})")
    steps = (q / st).quantize(Decimal("1"), rounding=ROUND_DOWN)
    if steps * st != q:
        raise ValueError(f"Quantity non alignée sur stepSize={step_size}: {quantity}")

def normalize_quantity(quantity: float, step_size: str) -> float:
    return floor_to_step(quantity, step_size)

def place_market_order(symbol: str, side: str, quantity: float = None, quote_order_qty: float = None, recv_window: int = 5000):
    if quantity is None and quote_order_qty is None:
        raise ValueError("Il faut fournir quantity ou quote_order_qty")
    if quantity is not None and quote_order_qty is not None:
        raise ValueError("Choisis quantity ou quote_order_qty, pas les deux")

    symbol_info = get_exchange_info(symbol)
    lot, market_lot, min_notional, notional = parse_filters(symbol_info)

    params = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "timestamp": int(time.time() * 1000),
        "recvWindow": recv_window,
    }

    if quantity is not None:
        qty = normalize_quantity(quantity, market_lot.get("stepSize", lot["stepSize"]))
        validate_quantity(
            qty,
            market_lot.get("minQty", lot["minQty"]),
            market_lot.get("maxQty", lot["maxQty"]),
            market_lot.get("stepSize", lot["stepSize"])
        )
        params["quantity"] = qty
    else:
        params["quoteOrderQty"] = quote_order_qty

    params["signature"] = sign_params(params)
    headers = {"X-MBX-APIKEY": API_KEY}

    try:
        r = session.post(BASE_URL + "/api/v3/order", headers=headers, params=params, timeout=10)
    except requests.RequestException as e:
        raise RuntimeError(f"Erreur réseau: {e}")

    if r.status_code >= 500:
        raise RuntimeError(f"Erreur serveur Binance {r.status_code}: {r.text}")

    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"Réponse non-JSON: {r.text}")

    if r.status_code >= 400:
        code = data.get("code")
        msg = data.get("msg", "")
        raise RuntimeError(f"Binance error {code}: {msg}")

    return data

def get_account_balance(asset: str) -> float:
    """Récupère le solde 'libre' (disponible) d'un actif spécifique."""
    params = {
        "timestamp": int(time.time() * 1000),
        "recvWindow": 5000
    }
    params["signature"] = sign_params(params)
    headers = {"X-MBX-APIKEY": API_KEY}

    try:
        r = session.get(BASE_URL + "/api/v3/account", headers=headers, params=params, timeout=10)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Erreur réseau lors de la récupération du solde: {e}")

    data = r.json()
    if r.status_code >= 400:
        raise RuntimeError(f"Binance error {data.get('code')}: {data.get('msg', '')}")

    for balance in data.get("balances", []):
        if balance.get("asset") == asset:
            return float(balance.get("free", 0.0))
    
    return 0.0 # Retourne 0 si l'actif n'est pas trouvé

def buy_max_sell_max(side: str):
    """Passe un ordre d'achat ou de vente pour la quantité maximale disponible."""
    symbol = "BTCUSDC"
    
    if side == 'BUY':
        # Acheter le maximum de BTC avec tous les USDC disponibles
        usdc_balance = get_account_balance("USDC")
        print(f"Solde disponible: {usdc_balance} USDC. Tentative d'achat maximum de BTC.")
        # On soustrait une petite marge pour éviter les erreurs de fonds insuffisants
        # dues aux frais ou à la volatilité.
        quote_quantity_to_use = usdc_balance * 0.99
        if quote_quantity_to_use < 10: # Le minimum notionnel est souvent autour de 10
            print("Fonds USDC insuffisants pour passer un ordre d'achat.")
            return None
        # return place_market_order(symbol=symbol, side="BUY", quote_order_qty=quote_quantity_to_use)
        return 1

    elif side == 'SELL':
        # Vendre tous les BTC disponibles pour des USDC
        btc_balance = get_account_balance("BTC")
        print(f"Solde disponible: {btc_balance} BTC. Tentative de vente totale.")
        if btc_balance <= 0:
            print("Aucun BTC disponible à la vente.")
            return None
        # return place_market_order(symbol=symbol, side="SELL", quantity=btc_balance)
        return 1
    
    else:
        raise ValueError("Le paramètre 'side' doit être 'BUY' ou 'SELL'")


if __name__ == "__main__":
    buy_max_sell_max('BUY')
