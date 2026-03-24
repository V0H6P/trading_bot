# On récupère les 15 bougies les plus récentes, on transforme en image, on prédit, et on passe l'ordre
# %% Imports
from image_generation import image_gen
from financial_analysis import predict_one_image
from gather_realtime_klines import get_klines
from place_order_demo import place_market_order
from cnn_image import PriceCNN
import joblib
import pandas as pd
import datetime
import time

if __name__ == '__main__':

    # %% Récupération du bot et du scaler

    scaler = joblib.load("Weights/scaler_15min.joblib")
    bot = PriceCNN()
    bot.load_weights(filename="cnn_best_15min.pth")

    last_processed_klines = None
    # %% La boucle (il faudra remplacer par un while true)
    while 1 :
        #  on vérifie que la minutes est 0, 1, 15, 16, 30, 31, 45, 46 et le cas échéant on fait un essai de récupération de bougies
        now = datetime.datetime.now()
        current_minute = now.minute

        if current_minute % 15 in (0, 1):
            print("Demande de bougie")
            # Récupération des bougies  
            klines = get_klines() #liste où chaque élément est un dictionnaire "open_time" : open_time, OHLCV, close_time
            if klines and klines != last_processed_klines:
                print("Nouvelle bougie arrivée")
                df = pd.DataFrame(klines) # Dataframe contenant les clé dico en colonne
                df.drop(columns=['open_time', 'close_time'], inplace=True)

                # Transformation en image
                image, _ = image_gen(df=df, train=False, scaler=scaler, real_time_data=True)

                # Prédiction par le modèle
                order = ['HOLD', 'SELL', 'BUY']
                prediction = predict_one_image(bot=bot, matrix=image['matrice'][0])
                if prediction == 0 :
                    print("HOLD")
                else :
                    side = order[prediction]
                    print(side)
                    place_market_order('BTCUSDT', side, 0.001)
                last_processed_klines = klines
            else :
                print("Pas de nouvelle bougie, on attend une minute")
        else :
            print("Ce n'est pas sur un quart d'heure, on attend")
        now = datetime.datetime.now()
        # l'idée est simple : On attend jusqu'au prochain quart d'heure plein pour éviter de surcharger le terminal
        # Step 1 : on attend la  prochaine minute pleine
        seconds_to_wait = 60 - now.second
        if seconds_to_wait != 60 :
            print(f"Attente de {seconds_to_wait} secondes jusqu'à la prochaine minute ({now.minute + 1 if now.minute < 59 else 0})...")
            time.sleep(seconds_to_wait)
        # Step 2 : on attend jusqu'au prochain quart
        current_minute = datetime.datetime.now().minute
        minute_to_wait = 15 - (current_minute%15)
        print(f"on attend {minute_to_wait} minutes avant de relancer le script")
        time.sleep(minute_to_wait*60)
        time.sleep(1)
            
