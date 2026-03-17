# On récupère les 15 bougies les plus récentes, on transforme en image, on prédit, et on passe l'ordre
# %% Imports
from image_generation import image_gen
from financial_analysis import predict_one_image
from gather_realtime_klines import get_klines
from place_order_demo import place_market_order
from cnn_image import PriceCNN
import joblib
import pandas as pd

# %% Récupération du bot et du scaler

scaler = joblib.load("Weights/scaler_15min.joblib")
bot = PriceCNN()
bot.load_weights(filename="cnn_best_15min.pth")

# %% La boucle (il faudra remplacer par un while true)

# Récupération des bougies
klines = get_klines() #liste où chaque élément est un dictionnaire "open_time" : open_time, OHLCV, close_time
df = pd.DataFrame(klines) # Dataframe contenant les clé dico en colonne
df.drop(columns=['open_time', 'close_time'], inplace=True)

# Transformation en image
image, _ = image_gen(df=df, train=False, scaler=scaler, real_time_data=True)
print(len(image))

# Prédiction par le modèle
order = ['HOLD', 'SELL', 'BUY']
prediction = predict_one_image(bot=bot, matrix=image['matrice'][0])
if prediction == 0 :
    print("HOLD")
else :
    side = order[prediction]
    place_market_order('BTCUSDT', side, 0.001)
