import numpy as np
from sql_to_df import read_open
import pandas as pd

# n = nombre de données d'entraînement
# p = nombre de paramètres
n = 14000
p = 9

Y = np.zeros((n))
X = np.zeros((n, p))



def fill_data(start_time, end_time, nb_of_points):
    # Pour la régression linéaire, on va utiliser une fenêtre glissante
    # X[i] = p valeurs consécutives de prix d'ouverture
    # Y[i] = la valeur suivante (à prédire)
    
    # Récupérer toutes les données nécessaires
    data = read_open(start_time, end_time, nb_of_points)

    if len(data) < n + p + 1:  # On a besoin d'au moins 14100 points (14000 + 99 + 1)
        print(f"Pas assez de données: {len(data)} points disponibles")
        return
    
    # Extraire les prix d'ouverture
    prices = data['open'].values
    
    for i in range(n):
        # X[i] contient 99 prix consécutifs
        X[i] = prices[i:i+p]
        # Y[i] est le prix suivant (celui qu'on veut prédire)
        Y[i] = prices[i+p]
    
    print(f"Données remplies: X.shape = {X.shape}, Y.shape = {Y.shape}")
    print(f"Exemple: X[0] = {X[0][:5]}... Y[0] = {Y[0]}")

# Appel de la fonction pour remplir les données
if __name__ == "__main__":
    fill_data("2024-01-01 00:00:00", "2025-12-31 23:59:59", 15000)
    
    # Vérification que les données sont bien remplies
    print(f"\nVérification:")
    print(f"X non-zéro: {np.count_nonzero(X)} / {X.size}")
    print(f"Y non-zéro: {np.count_nonzero(Y)} / {Y.size}")
    
    # Affichage des premières valeurs pour debug
    print(f"\nPremières valeurs de X[0]: {X[0][:10]}")
    print(f"Première valeur de Y: {Y[0]}")
        
theta_hat = np.linalg.inv(X.T @ X) @ X.T @ Y

print(f"\nParamètres estimés (theta_hat): {theta_hat[:10]}...")

def test_model_by_time(theta, start_time, end_time, nb_test_points=500):
    """
    Teste le modèle de régression linéaire sur une période de temps spécifique
    
    Args:
        theta: les paramètres du modèle (theta_hat)
        start_time: début de la période de test (format: "YYYY-MM-DD HH:MM:SS")
        end_time: fin de la période de test (format: "YYYY-MM-DD HH:MM:SS")
        nb_test_points: nombre maximum de points à utiliser pour le test
    
    Returns:
        dict: métriques de performance (MSE, MAE, précision directionnelle)
    """
    # Récupérer les données de test pour la période spécifiée
    # On ajoute 100 points supplémentaires pour avoir de la marge
    data = read_open(start_time, end_time, nb_test_points + p + 1)
    
    if len(data) < p + 1:  # On a besoin d'au moins 100 points (99 + 1)
        print(f"Pas assez de données pour le test. Données disponibles: {len(data)}")
        return None
    
    prices = data['open'].values
    
    # Calculer le nombre réel de points de test possible
    max_test_points = len(prices) - p
    actual_test_points = min(nb_test_points, max_test_points)
    
    if actual_test_points <= 0:
        print(f"Impossible de créer des données de test. Données disponibles: {len(prices)}")
        return None
    
    # Préparer les données de test
    X_test = np.zeros((actual_test_points, p))
    Y_test = np.zeros(actual_test_points)
    
    for i in range(actual_test_points):
        X_test[i] = prices[i:i+p]
        Y_test[i] = prices[i+p]
    
    # Faire les prédictions
    Y_pred = X_test @ theta
    
    # Calculer les métriques
    mse = np.mean((Y_test - Y_pred) ** 2)
    mae = np.mean(np.abs(Y_test - Y_pred))
    rmse = np.sqrt(mse)
    
    # Précision directionnelle (est-ce que le modèle prédit correctement la direction du mouvement ?)
    if len(Y_test) > 1:
        direction_actual = np.sign(Y_test[1:] - Y_test[:-1])
        direction_pred = np.sign(Y_pred[1:] - Y_test[:-1])  # Direction prédite vs prix actuel précédent
        directional_accuracy = np.mean(direction_actual == direction_pred)
    else:
        directional_accuracy = 0.0
    
    # Erreur relative moyenne
    mape = np.mean(np.abs((Y_test - Y_pred) / Y_test)) * (p + 1)
    
    results = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'Directional_Accuracy': directional_accuracy,
        'nb_test_points': actual_test_points,
        'start_time': start_time,
        'end_time': end_time,
        'Y_test': Y_test,
        'Y_pred': Y_pred
    }
    
    print(f"\n=== RÉSULTATS DU TEST (PÉRIODE: {start_time} à {end_time}) ===")
    print(f"Nombre de points de test: {actual_test_points}")
    print(f"MSE (Mean Squared Error): {mse:.6f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.6f}")
    print(f"MAE (Mean Absolute Error): {mae:.6f}")
    print(f"MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    print(f"Précision directionnelle: {directional_accuracy:.2%}")
    
    print(f"\nExemples de prédictions:")
    for i in range(min(5, actual_test_points)):
        print(f"  Réel: {Y_test[i]:.6f}, Prédit: {Y_pred[i]:.6f}, Précédent: {Y_test[i-1]:.6f}, Erreur: {abs(Y_test[i] - Y_pred[i]):.6f}")
    
    return results

# Exemple d'utilisation de la nouvelle fonction de test
if __name__ == "__main__":
    # Test sur une période spécifique (par exemple, mars 2024)
    test_results_march = test_model_by_time(theta_hat, "2025-09-10 00:00:00", "2026-03-31 23:59:59", 500)
    