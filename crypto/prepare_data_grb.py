from sql_to_df import read_open, sql_to_df_between_2_date, sql_to_df_between_2_date_OHLCVT
import pandas as pd
from sklearn.utils import resample
from sklearn.linear_model import LinearRegression
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def labelize(df : pd.DataFrame):
    '''df est un dataframe pandas contenant des prix et des timestamp
        return X_train, Y_train des dataframe contenant d'un part les prix, d'autre part l'évolution du prix'''
    n = len(df)
    print(" n =", n)
    nb_fenetre = n - 99 # ce sont des fenêtre glissante.

    samples = []
    labels = []
    try :
        y = 1/(max(0, nb_fenetre)) #crée une erreur si il y a moins de 100 points dans df.
        for i in range(nb_fenetre):
            sample = df['open'].iloc[i:i+99].tolist() #sélectionne 99 points depuis le point d'indice i
            label = int(df['open'].iloc[i+99] > df['open'].iloc[i+98]) # 0 pour une baisse, 1 pour une hausse
            samples.append(sample)
            labels.append([label])
        
        X = pd.DataFrame(samples)
        Y = pd.DataFrame(labels)
        return X,Y
    except ZeroDivisionError as e:
        print("Pas possible, il y a moins de 100 points !!!")
    except Exception as e:
        print("Erreur : ", e)
    return None, None   

def normal_set(start_time, nb_of_points=100):
    #on stocke les données sous la forme : 99 points, 1 label. Le tout sur une fenêtre glissante : (([a_O, ...., a_98], hausse(a_99)), ([a_1, ...., a_99], hausse(a_100)), etc...)
    df = read_open(start_time, nb_of_points)
    X, Y = labelize(df)
    if X != None :
        return X, Y
    else : 
        print("Erreur")
        return X, Y #ils seront None ici.


def bootstrap_set(start_time, nb_points, end_time):
    """nb_points : nombre de points que l'on veut dans le set final.
        start_time : point de départ pour la prise de donnée
        end_time : point final pour la prise de donnée"""
    df = sql_to_df_between_2_date(start_time, end_time)
    X, Y = labelize(df)
    print("nombre de points dans le dataset avant bootstrap : ", len(Y))
    print("nombre de points demandés pour le bootstrap : ", nb_points)
    X_boot, Y_boot = resample(X, Y, replace=True, n_samples=nb_points)
    return X_boot, Y_boot


def compute_rsi(close:pd.Series, period:int=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi

def compute_atr(df:pd.DataFrame, period=14):
    """"df doit contenir les colonnes high, low, close"""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, adjust=False).mean()

    return atr

def relativ_volume(volume:pd.Series, period=20):
    avg_volume = volume.rolling(window=period).mean()
    rel_vol = volume / avg_volume
    return rel_vol

def compute_hour(timestamp:pd.Series):
    return timestamp.dt.hour

def rolling_slope(series: pd.Series, window: int = 10) -> pd.Series:
    idx = np.arange(window).reshape(-1, 1)
    def slope(x):
        model = LinearRegression().fit(idx, x.values)
        return model.coef_[0]
    return series.rolling(window).apply(slope, raw=False)

def MA(df:pd.DataFrame, period=10):
    return df['close'].rolling(window=period).mean()

def golden_point(short:pd.Series, long:pd.Series):
    """ Croisement des Moving Average. 
    Si short croise du bas vers le haut -> hausse, donc label 1
    Si short croise du haut vers le bas -> baisse, donc label -1
    0 sinon (pas de croisement)
    """
    s = short.copy()
    l = long.copy()
    
    # État actuel
    actuel_inf = (s < l)
    actuel_sup = (s > l)
    
    # État précédent
    precedent_inf = actuel_inf.shift(1)
    precedent_sup = actuel_sup.shift(1)
    
    # Croisement vers le HAUT : avant en dessous, maintenant au-dessus ou égal
    f_haut = precedent_inf & (actuel_sup | (s == l))
    
    # Croisement vers le BAS : avant au-dessus, maintenant en dessous ou égal
    f_bas = precedent_sup & (actuel_inf | (s == l))
    
    return f_haut.astype(int) - f_bas.astype(int)


def target_TP_SL_ET(df: pd.DataFrame):
    """
    Calcule la target : premier événement qui arrive dans les 10 prochaines minutes :
    take_profit (+0.5%), stop_loss (-0.3%) ou la fin des 10 minutes.
    -1 : SL, 0 : end of time, 1 : TP
    :param df: dataframe des klines 1 minute OHLCV.
    """
    tp_pct = 0.005  # +0.5%
    sl_pct = -0.003 # -0.3%
    n = 10

    tp_hit = pd.DataFrame(False, index=df.index, columns=range(1, n+1))
    sl_hit = pd.DataFrame(False, index=df.index, columns=range(1, n+1))

    for k in range(1, n+1):
        tp_hit[k] = df['high'].shift(-k) >= df['close'] * (1 + tp_pct)
        sl_hit[k] = df['low'].shift(-k) <= df['close'] * (1 + sl_pct)

    # Trouver le premier événement pour chaque ligne
    first_tp = tp_hit.replace(False, np.nan).idxmax(axis=1, skipna=True) # Remplace les false par NaN, puis .idxmax(axis=1) renvoie le premier indice contenant 1 (tp atteint)
    first_sl = sl_hit.replace(False, np.nan).idxmax(axis=1, skipna=True)

    # Calcul du label
    target = []
    for i in df.index:
        tp_idx = first_tp.loc[i]
        sl_idx = first_sl.loc[i]
        if pd.isna(tp_idx) and pd.isna(sl_idx):
            target.append(0)
        elif pd.isna(tp_idx):
            target.append(-1)
        elif pd.isna(sl_idx):
            target.append(1)
        else:
            target.append(1 if tp_idx < sl_idx else -1)
    return pd.Series(target, index=df.index)


def target_TP_SL_ET_ATR(df: pd.DataFrame):
    """
    Calcule la target : premier événement qui arrive dans les 10 prochaines minutes :
    take_profit (prix + 2*atr), stop_loss (prix - atr) ou la fin des 10 minutes.
    -1 : SL, 0 : end of time, 1 : TP
    :param df: dataframe des klines 1 minute OHLCV.
    """

    n = 10

    tp_hit = pd.DataFrame(False, index=df.index, columns=range(1, n+1))
    sl_hit = pd.DataFrame(False, index=df.index, columns=range(1, n+1))

    for k in range(1, n+1):
        tp_hit[k] = df['high'].shift(-k) >= df['close'] + 2*df['atr_14']
        sl_hit[k] = df['low'].shift(-k) <= df['close'] - 2*df['atr_14']

    # Trouver le premier événement pour chaque ligne
    first_tp = tp_hit.replace(False, np.nan).idxmax(axis=1, skipna=True) # Remplace les false par NaN, puis .idxmax(axis=1) renvoie le premier indice contenant 1 (tp atteint)
    first_sl = sl_hit.replace(False, np.nan).idxmax(axis=1, skipna=True)

    # Calcul du label
    target = []
    for i in df.index:
        tp_idx = first_tp.loc[i]
        sl_idx = first_sl.loc[i]
        if pd.isna(tp_idx) and pd.isna(sl_idx):
            target.append(0)
        elif pd.isna(tp_idx):
            target.append(-1)
        elif pd.isna(sl_idx):
            target.append(1)
        else:
            target.append(1 if tp_idx < sl_idx else -1)
    return pd.Series(target, index=df.index)

def preprocess(df:pd.DataFrame):
    """
    Docstring for preprocess
    
    :param df: Description : dataframe 1 min des bougies contenant les colonnes Open, High, Low, Close, Volume ainsi qu'un timestamp.
    :type df: pd.DataFrame
    """

    # Calcul du log return entre la ligne t et la ligne t-1, stocké dans la ligne t
    df['log_return'] = np.log(df['close'] / df["close"].shift(1)) #.shift(n) récupère la donnée de la ligne t-n
    
    # Calcul des lag_return : la ligne t aura les infos des log return des lignes avant elles. Ca "remplace" le fait de mettre 99 prix en entrée : ici on a 99 lag return
    # index_i = [1, 4, 6, 9, 94, 2, 97, 79, 14] # liste des lagreturn les plus utiles pour catboost ("étude faites dans gradient_boosting.")
    index_i = [i for i in range(1, 100)]
    lagged = pd.DataFrame(
        {f'return_lag{i}': df["log_return"].shift(i) for i in index_i},
        index=df.index
    )
    df = pd.concat([df, lagged], axis=1)

    # Log return Open-to-High et Open-to-Low 
    df['log_return_open_high'] = np.log(df['high'] / df['open'])
    df['log_return_open_low'] = np.log(df['low'] / df['open'])

    
    # Calcul de RSI_i
    df["rsi_14"] = compute_rsi(df["close"], period=14)
    df["rsi_6"] = compute_rsi(df["close"], period=6)
    df["rsi_28"] = compute_rsi(df["close"], period=28)

    # Calcul de atr_i_normalisé
    df['atr_14'] = compute_atr(df, period=14)
    df["atr_14_norm"] = df['atr_14'] / df["close"]

    # Calcul du volume relatif : taille des bougies relativement aux 20 dernières.
    df["relativ_volume_20"] = relativ_volume(df["volume"], period=20)

    # Colonne heure de la journée
    df["Hour"] = compute_hour(df['timestamp'])

    # calcul des label :
    # df['target'] = (df["close"].shift(-1) > df["close"]).astype(int) # Classification binaire 1 si le prix de la prochaine minute est plus grand,  0 sinon
    df['target'] = target_TP_SL_ET_ATR(df)

    # Calcul du spread :
    df["spread_HL/C"] = (df["high"] - df["low"])/df["close"]

    # Indicateur Movering Average
    df['MA_10'] = MA(df)
    df['MA_50'] = MA(df, period=50)
    df['golden_cross'] = golden_point(df['MA_10'], df['MA_50'])

    # Rolling slope : donne le sens de variation sur les 10 derniers points
    # df['rolling_slope'] = rolling_slope(df['close'])

    # Calcul des bougies 1h et 15 min ainsi que les rsi_14 respectifs.
    df = df.set_index('timestamp') # l'index de ligne est maintenant le timestamp : necessaire pour les calculs qui suivent. Attention, la colonne timestamp n'existe plus.
    df_1h = df.resample('1h').agg({
    'open': 'first',
    'high': 'max',
    'low': 'min',
    'close': 'last',
    'volume': 'sum'
    })

    df_1h['rsi_14'] = compute_rsi(df_1h['close'])
    df_1h['rsi_14_prev'] = df_1h['rsi_14'].shift(1) #pour évite le look-ahead bias
    df['rsi_14_1h'] = df.index.map(lambda t: df_1h['rsi_14_prev'].asof(t)) # A chaque minute on associe le rsi_14 de l'heure finie


    df_15min = df.resample('15min').agg({
    'open': 'first',
    'high': 'max',
    'low': 'min',
    'close': 'last',
    'volume': 'sum'
    })

    df_15min['rsi_14'] = compute_rsi(df_15min['close'])
    df_15min['rsi_14_prev'] = df_15min['rsi_14'].shift(1) #pour évite le look-ahead bias
    df['rsi_14_15m'] = df.index.map(lambda t: df_15min['rsi_14_prev'].asof(t))

    # On ne garde que 20 % des lignes dont target est 0 (pour que le modèle se concentre sur les mouvements)
    non_zero_mask = df['target'] != 0
    zero_sample = df[df['target'] == 0].sample(frac=0.2, random_state=42)
    df = pd.concat([df[non_zero_mask], zero_sample]).sort_index()

    # supprime les lignes qui ont des NaN (pas possible de calculer les valeurs, typiquemement la première ligne)
    df.dropna(inplace=True)

    # enlève les colonnes qui ne servent plus (OHLCV)
    df.drop(columns=["open", "high", "low", "close", "volume"], inplace=True)
    return df


if __name__ == "__main__":
    start_time = "2025-11-15 00:00:00"
    end_time = "2025-12-04 17:20:00"
    df = sql_to_df_between_2_date_OHLCVT(start_time, end_time)
    df = preprocess(df)
    # Y_test = df['target']
    # p_0_test = -(Y_test.abs().sum() - len(Y_test))/len(Y_test) # Proportion de 0 dans les targets.
    # p_m1_test = len(Y_test[Y_test<0])/len(Y_test) # Proportion de -1 dans les targets.
    # p_1_test = len(Y_test[Y_test>0])/len(Y_test)
    # print(f"test :-1 : {p_m1_test}, 0 : {p_0_test}, 1 : {p_1_test}")
    print(df)



# pour l'instant dans la base de donnée trading, table BTCUSDT, les points sont entre 2025-11-15 00:00:00 et 2025-12-04 17:20:00 pour un total de 28401 point.