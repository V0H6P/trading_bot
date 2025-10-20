import torch
import torch.nn as nn #pour faire des réseaux de neurones
import torch.optim as optim #contient les optimiseurs (SDG, Adam,...)
from torchvision import datasets, transforms #contient les biblitothèques connues de données.
from torch.utils.data import DataLoader ,TensorDataset #permet de charger les données par petit lots pour ne pas trop ralentir la machine.
import numpy as np
from sql_to_df import read_open
import pandas as pd

n = 14000

Y = np.zeros((n))
X = np.zeros((n, 99))

def fill_data(start_time, end_time, nb_of_points): # On pourra directement l'importer depuis le fichier lin_reg.py
    # Pour la régression linéaire, on va utiliser une fenêtre glissante
    # X[i] = 99 valeurs consécutives de prix d'ouverture
    # Y[i] = la valeur suivante (à prédire)
    
    # Récupérer toutes les données nécessaires
    data = read_open(start_time, end_time, nb_of_points)
    
    if len(data) < n + 99 + 1:  # On a besoin d'au moins 14100 points (14000 + 99 + 1)
        print(f"Pas assez de données: {len(data)} points disponibles")
        return
    
    # Extraire les prix d'ouverture
    prices = data['open'].values
    
    for i in range(n):
        # X[i] contient 99 prix consécutifs
        X[i] = prices[i:i+99]
        # Y[i] est le prix suivant (celui qu'on veut prédire)
        Y[i] = prices[i+99]
    
    print(f"Données remplies: X.shape = {X.shape}, Y.shape = {Y.shape}")
    print(f"Exemple: X[0] = {X[0][:5]}... Y[0] = {Y[0]}")

def fill_data_train(start_time, end_time, nb_of_points):
    """Formate les données de test dans une dataframe DataLoader pour faciliter l'entraînement du réseau de neurones"""
    fill_data(start_time, end_time, nb_of_points)
    # transformation des numpy arrays en tensor pytorch
    Xt  = torch.tensor(X, dtype=torch.float32)
    #print(Xt.shape) # -> torch.Size([14000, 99]) : 14000 "listes" de 99 variables chacunes
    Yt = torch.tensor(Y,dtype=torch.float32 )
    # on va maintenant stocker ces tenseurs dans une dataframe DataLoader, facilitant le traitement pour l'entraînement.
    train_dataset = TensorDataset(Xt, Yt)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    # A ce stade, nos données d'entraînement sont prêtes.
    return train_loader

class Nn_price_prediction(nn.Module): #la classe du réseau de neurones
    def __init__(self):
        super(Nn_price_prediction, self).__init__()


if __name__ == '__main__':
    print("début de test")
    try :
        train_loader = fill_data_train("2024-01-01 00:00:00", "2025-12-31 23:59:59", 15000)
    except Exception as e:
        print("erreur : ", e)
    finally :
        print("fin de test")

