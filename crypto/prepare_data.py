from sql_to_df import read_open, sql_to_df_between_2_date
import pandas as pd
from sklearn.utils import resample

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
    X_boot, Y_boot = resample(X, Y, replace=True, n_samples=nb_points, random_state=42)
    return X_boot, Y_boot


if __name__ == "__main__":
    start_time = "2025-11-15 00:00:00"
    end_time = "2025-12-04 17:20:00"
    nb_points = 1000
    X, Y = bootstrap_set(start_time, nb_points, end_time)
    print(Y.head())

# pour l'instant dans la base de donnée trading, table BTCUSDT, les points sont entre 2025-11-15 00:00:00 et 2025-12-04 17:20:00 pour un total de 28401 point.