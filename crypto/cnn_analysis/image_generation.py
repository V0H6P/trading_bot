import ta.momentum as tam
import ta.trend as tat
import pandas as pd
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
import torch
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

#%% Pour récupérer les données
ENGINE_URL = "mysql+pymysql://trading_user:MotDePasseUltraSecret42!@localhost:3306/trading"
engine = create_engine(ENGINE_URL)


def sql_to_df_between_2_date_OHLCVT(start_time, end_time, table:str='btcusdt_1h'):
    """
    Docstring for sql_to_df_between_2_date_OHLCVT

    Renvoie un dataframe pandas contenant OHLCVT entre les dates précisées depuis la table précisée
    
    :param start_time: date de début au format YYYY-MM-DD hh:mm:ss
    :param end_time: date de fin, même format
    :param table: nom de la table dans laquelle chercher les données : btcusdt (1min), btcusdt_15min, btcusdt_1h
    :type table: str
    """
    query = f"select timestamp, open, high, low, close, volume from {table} where timestamp >= '{start_time}' and timestamp < '{end_time}' order by timestamp;"
    return pd.read_sql(query, con=engine)

#%% Pour le feature ingineering

def label_intermedediary(temp):
    # temp est un ndarray si raw=True, sinon une Series
    vals = temp if isinstance(temp, np.ndarray) else temp.to_numpy()
    mid = len(vals) // 2

    v_mid = vals[mid]
    v_max = vals.max()
    v_min = vals.min()

    # 2 si le centre fait partie des maxima 
    # 1 si le centre fait partie des minima 
    # 0 sinon
    if v_mid == v_max:
        return 2
    elif v_mid == v_min:
        return 1
    else:
        return 0

def LabellingVector(close:pd.Series, window:int=11):
    """Window doit être impair"""
    return close.rolling(window, center=True).apply(label_intermedediary)


def WilliamRIndicator(high:pd.Series, low:pd.Series, close:pd.Series, window:int = 14):
    max_high = high.rolling(window).max()
    min_low = low.rolling(window).min()
    denominateur = (min_low - max_high).where(min_low - max_high !=0) #évite division par zéro et remplace par NaN
    return 100*(max_high - close)/(min_low - max_high)

def CMFIndicator(high:pd.Series, low:pd.Series, close:pd.Series, volume:pd.Series ,window:int = 21):
    multiplier = (2*close - high - low)/((high - low).where((high - low)!=0))
    MFV = volume*multiplier # MoneyFlowVolume
    volume_sum = volume.rolling(window).sum()
    volume_sum = volume_sum.where(volume_sum != 0)
    return MFV.rolling(window).sum()/volume_sum

def CMOIndicator(close: pd.Series, window: int = 14):
    dc = close.diff()
    u = dc.clip(lower=0) # equivalent à un .apply(ReLU)
    d = (-dc).clip(lower=0)

    us = u.rolling(window).sum()
    ds = d.rolling(window).sum()
    denom = (us + ds).replace(0, pd.NA)

    return 100 * (us - ds) / denom

def technical_indicator(df:pd.DataFrame, real_time_data:bool=False):
    """df doit contenir high, low, close, volume
    Procédural, rajoute les colonnes des indicateurs et le label et enlève les autres
    Si real_time_data = True, alors on nne calcul pas les labels car on veut juste générer les images pour les donner à manger au cnn.
    """
    # df.drop(columns='timestamp', axis=1, inplace=True)
    df['wma_9'] = tat.WMAIndicator(df['close']).wma() #1
    df['ema_14'] = tat.EMAIndicator(df['close']).ema_indicator() #2
    df['sma_14'] = tat.SMAIndicator(df['close'], window=14).sma_indicator() #3
    df['hma_16'] = tat.WMAIndicator(2*tat.WMAIndicator(df['close'], window=8).wma() - tat.WMAIndicator(df['close'], window=16).wma(), window=4).wma() #4
    df["emarema"] = tat.EMAIndicator(df['ema_14']).ema_indicator() #temporaire pour tema
    df["tema_14"] = 3*df["ema_14"] - 3*df['emarema'] + tat.EMAIndicator(df['emarema']).ema_indicator() #5
    df.drop(columns="emarema", axis=1, inplace=True)
    df['psar'] = tat.PSARIndicator(df['high'], df['low'], df['close']).psar() #11
    df['rsi_14'] = tam.RSIIndicator(df['close'], window=14).rsi() #0
    df['cci_20'] = tat.CCIIndicator(df["high"], df['low'], df['close']).cci() #6
    df["macd_26_12"] = tat.MACD(df['close']).macd() #7
    df["ppo_26_12"] = tam.PercentagePriceOscillator(df['close']).ppo() #8
    df['roc_12'] = tam.ROCIndicator(df["close"]).roc() #9
    df["adx_14"] = tat.ADXIndicator(df['high'], df['low'], df["close"]).adx() #10
    df['williamR_14'] = WilliamRIndicator(df['high'], df['low'], df["close"]) #12
    df['cmf_21'] = CMFIndicator(df['high'], df['low'], df['close'], df['volume']) #13
    df['cmo_14'] = CMOIndicator(df['close']) #14

    if not real_time_data:
        df['label'] = LabellingVector(df['close'])

    # supprime les lignes qui ont des NaN
    df.dropna(inplace=True)

    # enlève les colonnes qui ne servent plus (OHLCV)
    columns=["open", "high", "low", "close", "volume", "timestamp"]
    raw = df[columns]
    df.drop(columns=columns, inplace=True)
    return raw

class MissingScalerError(Exception):
    """Levée quand scaler est absent alors qu'il est requis"""
    pass

class TrainWithRealTimeData(Exception):
    """Levée quand on appelle la fonction image_gen avec train = True et real_time_data = True, ce qui n'a pas de sens, car si real_time_data = True, on veut
    créer des images en temps réel pour trader, on veut pas entraîner le modèle"""
    pass

def image_gen(df:pd.DataFrame, train:bool, scaler:MinMaxScaler = None, real_time_data:bool=False):
    """prend en entrée un dataframe brut OHLCVT, et renvoie un dataframe pandas (image) contenant les matrices images et les labels.
    Chaque ligne de df est une bougie, chaque élément de image est la matrice associé à cette bougie et le label
    Le scaler est nécessaire que si train = False, le scaler fit sur les données d'entraînement (pas sur tout le dataframe pour éviter les fuites de données.) Il est paramétré avec l'argument feature_range=(-1, 1)"""
    # on utilise les indicateurs techniques
    raw = technical_indicator(df, real_time_data=real_time_data)
    cols = [c for c in df.columns if c!='label']

    if real_time_data:
        if train :
            raise TrainWithRealTimeData("Vous ne pouvez pas appeler la fonction avec train = real_time_data = true")
        elif scaler is None:
            raise MissingScalerError("Scaler obligatoire quand train = False")
        else : 
            df[cols] = scaler.transform(df[cols])
            matrices = [df.iloc[i:i+15].to_numpy() for i in range(len(df) - 15 + 1)]
            image = pd.DataFrame({"matrice": matrices})
            return image, raw[14:].reset_index(drop=True)
            

    if not train:
        if scaler is None:
            raise MissingScalerError("Scaler obligatoire quand train = False")
        else :
            df[cols] = scaler.transform(df[cols])
            label = df['label'].reset_index(drop=True)
            features = df.drop(columns="label").reset_index(drop=True)
            matrices = [features.iloc[i:i+15].to_numpy() for i in range(len(df) - 15 + 1)]
            y = label.iloc[14:].to_numpy()
            image = pd.DataFrame({"matrice": matrices, "label":y})
            return image, raw[14:].reset_index(drop=True)
    elif train :
        scaler = MinMaxScaler(feature_range=(-1,1))
        df[cols] = scaler.fit_transform(df[cols])
        label = df['label'].reset_index(drop=True)
        features = df.drop(columns="label").reset_index(drop=True)
        matrices = [features.iloc[i:i+15].to_numpy() for i in range(len(df) - 15 + 1)]
        y = label.iloc[14:].to_numpy()
        image = pd.DataFrame({"matrice": matrices, "label":y})
        return image, scaler, raw[14:].reset_index(drop=True)
    




#%% Pour le test

if __name__ == "__main__":
    start_time = "2024-09-01 00:00:00"
    end_time = "2026-02-10 00:00:00"
    df = sql_to_df_between_2_date_OHLCVT(start_time, end_time)
    image, scaler, _ = image_gen(df, train=True)
    # print(image.head())
    idx = 10000
    ma_matrice = image["matrice"][idx]
    label = image["label"][idx]
    print(label)

    plt.figure(figsize=(8, 4))
    plt.imshow(ma_matrice, aspect='auto', cmap='gray')
    plt.colorbar()
    plt.title("Matrice")
    plt.xlabel("Features")
    plt.ylabel("Time steps")
    plt.show()

    # labels_voulus = [1, 2, 0]
    # matrices = []

    # for lab in labels_voulus:
    #     subset = image.loc[image["label"] == lab, "matrice"]
    #     if subset.empty:
    #         matrices.append(None)
    #     else:
    #         matrices.append(subset.iloc[0])  # première matrice de ce label

    # fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # for ax, mat, lab in zip(axes, matrices, labels_voulus):
    #     if mat is None:
    #         ax.set_title(f"Label {lab} (absent)")
    #         ax.axis("off")
    #         continue

    #     im = ax.imshow(mat, aspect="auto", cmap="gray")
    #     ax.set_title(f"Label {lab}")
    #     ax.set_xlabel("Features")
    #     ax.set_ylabel("Time steps")

    # plt.tight_layout()
    # plt.show()