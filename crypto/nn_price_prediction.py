import torch
import torch.nn as nn #pour faire des réseaux de neurones
import torch.optim as optim #contient les optimiseurs (SDG, Adam,...)
from torchvision import datasets, transforms #contient les biblitothèques connues de données.
from torch.utils.data import DataLoader #permet de charger les données par petit lots pour ne pas trop ralentir la machine.
import numpy as np
from sql_to_df import read_open
import pandas as pd

n = 14000

Y = np.zeros((n))
X = np.zeros((n, 99))

def fill_data(start_time, end_time, nb_of_points):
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


if __name__ == '__main__':
    print("début de test")
    fill_data("2024-01-01 00:00:00", "2025-12-31 23:59:59", 15000)
    print("ok jusqu'ici")
