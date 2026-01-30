from sql_to_df import read_open
import pandas as pd

def prepare_data(start_time, nb_of_points=100):
    #on stocke les données sous la forme : 99 points, 1 label. Le tout sur une fenêtre glissante : (([a_O, ...., a_98], hausse(a_99)), ([a_1, ...., a_99], hausse(a_100)), etc...)
    df = read_open(start_time, nb_of_points)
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


if __name__ == "__main__":
    start_time = "2025-11-15 00:00:00"
    nb_points = 1000
    X, Y = prepare_data(start_time, nb_points)
    print(X.head())
