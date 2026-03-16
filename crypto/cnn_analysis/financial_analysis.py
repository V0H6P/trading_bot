from image_generation import image_gen, sql_to_df_between_2_date_OHLCVT
from cnn_image import PriceCNN
import joblib
import pandas as pd
import torch
import numpy as np

def predict_one_image(bot, matrix, return_proba=False, device="cpu"):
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
    device = torch.device(device)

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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = sql_to_df_between_2_date_OHLCVT("2026-01-10 01:00:00", "2026-02-10 00:00:00")
scaler = joblib.load("Weights/scaler.joblib")
bot = PriceCNN()
bot.load_weights()
images, raw = image_gen(df.copy(), train=False, scaler=scaler)
matrices, label = images['matrice'], images['label']

Capital = 1000 # $
Capital_BTC = 0 # en unité de btc
Patrimoine = []
n = len(images)
# print("n :", n)
fees = .001 # 0.1 %

for i in range(1,n):
    label = predict_one_image(bot, matrices[i], device=device)
    if Capital_BTC == 0: # On attend le premier ordre buy
        if label == 2: # BUY
            Capital_BTC = (Capital*(1-fees)) / raw["close"][i-1]
            Capital = 0
    else :
        if label == 1 : #SELL
            Capital = Capital_BTC * raw['close'][i-1]*(1 - fees)
            Capital_BTC = 0
    Patrimoine.append(Capital + Capital_BTC*raw["close"][i-1]) #un point toutes les heures


import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(Patrimoine)
plt.title("Évolution du Patrimoine")
plt.xlabel("Heures")
plt.ylabel("Patrimoine ($)")
plt.grid(True)
plt.show()





