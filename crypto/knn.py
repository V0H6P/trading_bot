import numpy as np
from sql_to_df import read_open
import pandas as pd
# n = nombre de données d'entraînement
# p = nombre de paramètres
n = 100
p = 10
epsilon = 0.5



def fill_data(n,p, epsilon):
    
    X = np.zeros((n, p))
    Y = np.zeros((n))

    # Pour le KNN, on va utiliser une fenêtre glissante
    # X[i] = p valeurs consécutives de prix d'ouverture
    # Y[i] = 1 si le prix suivant est plus grand que epsilon, -1 si plus petit que -epsilon, 0 sinon

    nb_of_points = n +p + 1
    # Récupérer toutes les données nécessaires
    data = read_open("2025-11-15 00:00:00", nb_of_points)   
    if len(data) < n + p + 1:  # On a besoin d'au moins 14100 points (14000 + 99 + 1)
        print(f"Pas assez de données: {len(data)} points disponibles")
        return
    # Extraire les prix d'ouverture
    prices = data['open'].values    
    for i in range(n):
        # X[i] contient p prix consécutifs
        X[i] = prices[i:i+p]
        # Y[i] est le prix suivant (celui qu'on veut prédire)
        price_diff = prices[i+p] - prices[i+p-1]
        if price_diff > epsilon:
            Y[i] = 1
        elif price_diff < -epsilon:
            Y[i] = -1
        else:
            Y[i] = 0    
    
    return X, Y

X, Y = fill_data(n, p, epsilon)
print(f"Données remplies: X.shape = {X.shape}, Y.shape = {Y.shape}")
print(f"Exemple: X[0] = {X[0][:5]}... Y[0] = {Y[0]}")   
from sklearn.neighbors import KNeighborsClassifier  
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X, Y)
print("Modèle KNN entraîné.")

    
    
    