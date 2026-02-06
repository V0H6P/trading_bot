import numpy as np
from sympy import degree
from sql_to_df import read_open
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

n = 10000 # 45000 -> env. 1 mois de données
p = 500
epsilon = 0 

def fill_data(n,p, epsilon, start_time):
    
    X = np.zeros((n, p))
    Y = np.zeros((n))

    # On va utiliser une fenêtre glissante
    # X[i] = p valeurs consécutives de prix d'ouverture
    # Y[i] = 1 si le prix suivant est plus grand que epsilon, -1 si plus petit que -epsilon, 0 sinon

    nb_of_points = n +p + 1
    # Récupérer toutes les données nécessaires
    data = read_open(start_time, nb_of_points)   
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

X, Y = fill_data(n, p, epsilon, "2025-10-1 00:00:00")

# Traitement des données pour la régression logistique
scaler = StandardScaler()
poly = PolynomialFeatures(2)


X = scaler.fit_transform(X)
X_poly = poly.fit_transform(X)
X_test, Y_test = fill_data(1000, p, epsilon, "2025-12-1 00:00:00")
X_test = scaler.transform(X_test)
X_test_poly = poly.transform(X_test)

# Entraînement du modèle de régression logistique
logistic_model = LogisticRegression(max_iter=100000)
logistic_model.fit(X_poly, Y)

# Précision du modèle de régression logistique
accuracy = logistic_model.score(X_test_poly, Y_test)
print(f"Précision du modèle de régression logistique avec polynôme degré 2: {accuracy * 100:.2f}%")  
