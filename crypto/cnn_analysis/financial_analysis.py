from image_generation import image_gen, sql_to_df_between_2_date_OHLCVT
from cnn_image import PriceCNN
import joblib
import pandas as pd
import torch
import numpy as np

def predict_one_image(bot, matrix, return_proba=False):
    """
    Prédit le label d'une seule matrice image avec PriceCNN.

    Paramètres
    ----------
    bot : PriceCNN
        Modèle déjà instancié + poids chargés.
    matrix : np.ndarray | torch.Tensor | list
        Matrice 2D de shape (15, 15).
    return_proba : bool
        Si True, renvoie aussi les probabilités softmax.
    device : str | torch.device
        "cpu" ou "cuda".

    Retour
    ------
    int
        Label prédit (0, 1 ou 2)
    ou
    tuple(int, np.ndarray)
        (label, probabilités) si return_proba=True
    """
    bot.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(matrix, torch.Tensor):
        x = matrix.detach().clone().float()
    else:
        x = torch.tensor(np.array(matrix), dtype=torch.float32)

    if x.ndim != 2 or x.shape != (15, 15):
        raise ValueError(f"matrix doit être de shape (15, 15), reçu {tuple(x.shape)}")

    # [15,15] -> [1,1,15,15]
    x = x.unsqueeze(0).unsqueeze(0).to(device)
    bot = bot.to(device)

    with torch.no_grad():
        logits = bot(x)                     # [1, 3]
        pred = int(logits.argmax(dim=1).item())

        if return_proba:
            proba = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            return pred, proba

    return pred


if __name__ == "__main__":
    df = sql_to_df_between_2_date_OHLCVT("2023-09-01 01:00:00", "2023-10-01 01:00:00", table="btcusdt_15min")
    scaler = joblib.load("Weights/scaler_15min.joblib")
    bot = PriceCNN()
    bot.load_weights(filename="cnn_best_15min.pth")
    images, raw = image_gen(df.copy(), train=False, scaler=scaler)
    matrices, label = images['matrice'], images['label']
    

    order = []
    Capital_bnh = 200 # $
    Capital = 200 # $
    Capital_BTC = 0 # en unité de btc
    Patrimoine = []
    n = len(images)
    # print("n :", n)
    fees = .001 # 0.1 %

    quantity_btc_bnh = (Capital*(1-fees))/raw['close'][0] # quantité de BTC
    BTC_values = [quantity_btc_bnh*raw['close'][0]]

    for i in range(1,n):
        label = predict_one_image(bot, matrices[i])
        order.append(label)
        if Capital_BTC == 0: # On est en cash, on cherche à acheter
            if label == 2: # BUY
                # le modèle détecte un pic, donc un fort mouvement haussier récent
                # Stratégie, on achète dans le momentum haussier
                Capital_BTC = (Capital*(1-fees)) / raw["open"][i]
                Capital = 0
        else : # on a du btc, on cherche à vendre
            if label == 1 : #SELL
                # le modèle detecte un creux, donc une tendance baissière récente, on vend dans le momentum
                Capital = Capital_BTC * raw['open'][i]*(1 - fees)
                Capital_BTC = 0
        Patrimoine.append(Capital + Capital_BTC*raw["open"][i]) #un point toutes les heures
        current_bnh_value = quantity_btc_bnh*raw["open"][i]
        BTC_values.append(current_bnh_value) # Ce que valent actuellement les 1000$ de BTC



    import matplotlib.pyplot as plt



    plt.figure(figsize=(12, 6))
    plt.plot(Patrimoine, label="Patrimoine")
    plt.plot(BTC_values, label="B&H")
    plt.title("Évolution du Patrimoine Vs Buy & Hold")
    plt.xlabel("15 minutes")
    plt.ylabel("Patrimoine ($)")
    plt.legend()
    plt.grid(True)
    plt.show()





