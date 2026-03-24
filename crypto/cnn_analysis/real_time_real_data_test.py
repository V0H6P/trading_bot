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

    # %% Les variables de simulation

    capital_initial = 200 # $
    capital_dollars = 200
    capital_BTC = 0
    fee = .001
    patrimoine = 200

    # %% La boucle (il faudra remplacer par un while true)
    while 1 :
        #  on vérifie que la minutes est 0, 1, 15, 16, 30, 31, 45, 46 et le cas échéant on fait un essai de récupération de bougies
        now = datetime.datetime.now()
        current_minute = now.minute

        if current_minute % 15 in (0, 1):
            with open("real_time_data_track.csv", "a") as f:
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
                    side = order[prediction]
                    if prediction == 0 :
                        print("HOLD")
                        real_side = side
                    else :
                        print(side)
                        close = klines[-1]['close']
                        if side == "BUY":
                            if capital_dollars != 0:
                                capital_BTC = (capital_dollars*(1-fee))/close
                                capital_dollars = 0
                                real_side = side
                            else :
                                real_side = 'HOLD' # si on prend pas la transaction, c'est comme si on avait hold

                        else :
                            if capital_BTC != 0:
                                capital_dollars = capital_BTC*close(1-fee)
                                capital_BTC = 0
                                real_side = side
                            else :
                                real_side = 'HOLD'
                        
                    patrimoine = capital_BTC*close + capital_dollars
                    

                    now = datetime.datetime.now()
                    f.write(f"{now.strftime('%Y-%m-%d %H:%M:%S')}, {real_side}, {patrimoine}\n")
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
        # Step 2 : on attend jusqu'au prochain quart si la minute atteinte n'est pas déjà un quart d'heure plein
        current_minute = datetime.datetime.now().minute
        modulo = current_minute%15
        if modulo != 0:
            minute_to_wait = 15 - (modulo)
            print(f"on attend {minute_to_wait} minutes avant de relancer le script")
            time.sleep(minute_to_wait*60)
        time.sleep(1)