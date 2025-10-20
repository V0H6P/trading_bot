import numpy as np
from sql_to_df import read_open
import pandas as pd

Y = np.zeros((14000))
X = np.zeros((14000, 99))

def fill_data():
    # Pour la régression linéaire, on va utiliser une fenêtre glissante
    # X[i] = 99 valeurs consécutives de prix d'ouverture
    # Y[i] = la valeur suivante (à prédire)
    
    # Récupérer toutes les données nécessaires
    data = read_open("2024-01-01 00:00:00", "2025-12-31 23:59:59", 15000)
    
    if len(data) < 14100:  # On a besoin d'au moins 14100 points (14000 + 99 + 1)
        print(f"Pas assez de données: {len(data)} points disponibles")
        return
    
    # Extraire les prix d'ouverture
    prices = data['open'].values
    
    for i in range(14000):
        # X[i] contient 99 prix consécutifs
        X[i] = prices[i:i+99]
        # Y[i] est le prix suivant (celui qu'on veut prédire)
        Y[i] = prices[i+99]
    
    print(f"Données remplies: X.shape = {X.shape}, Y.shape = {Y.shape}")
    print(f"Exemple: X[0] = {X[0][:5]}... Y[0] = {Y[0]}")

# Appel de la fonction pour remplir les données
if __name__ == "__main__":
    fill_data()
    
    # Vérification que les données sont bien remplies
    print(f"\nVérification:")
    print(f"X non-zéro: {np.count_nonzero(X)} / {X.size}")
    print(f"Y non-zéro: {np.count_nonzero(Y)} / {Y.size}")
    
    # Affichage des premières valeurs pour debug
    print(f"\nPremières valeurs de X[0]: {X[0][:10]}")
    print(f"Première valeur de Y: {Y[0]}")
        
theta_hat = np.linalg.inv(X.T @ X) @ X.T @ Y

print(f"\nParamètres estimés (theta_hat): {theta_hat[:10]}...")

def test_model(theta, start_index=14099, nb_test_points=500):
    """
    Teste le modèle de régression linéaire sur les données restantes
    
    Args:
        theta: les paramètres du modèle (theta_hat)
        start_index: index de début pour les données de test (après les données d'entraînement)
        nb_test_points: nombre de points à utiliser pour le test
    
    Returns:
        dict: métriques de performance (MSE, MAE, précision directionnelle)
    """
    # Récupérer plus de données pour avoir des données de test
    data = read_open("2024-01-01 00:00:00", "2025-12-31 23:59:59", start_index + nb_test_points + 100)
    
    if len(data) < start_index + nb_test_points + 99:
        print(f"Pas assez de données pour le test. Données disponibles: {len(data)}")
        return None
    
    prices = data['open'].values
    
    # Préparer les données de test
    X_test = np.zeros((nb_test_points, 99))
    Y_test = np.zeros(nb_test_points)
    
    for i in range(nb_test_points):
        X_test[i] = prices[start_index + i:start_index + i + 99]
        Y_test[i] = prices[start_index + i + 99]
    
    # Faire les prédictions
    Y_pred = X_test @ theta
    
    # Calculer les métriques
    mse = np.mean((Y_test - Y_pred) ** 2)
    mae = np.mean(np.abs(Y_test - Y_pred))
    rmse = np.sqrt(mse)
    
    # Précision directionnelle (est-ce que le modèle prédit correctement la direction du mouvement ?)
    direction_actual = np.sign(Y_test[1:] - Y_test[:-1])
    direction_pred = np.sign(Y_pred[1:] - Y_test[:-1])  # Direction prédite vs prix actuel précédent
    directional_accuracy = np.mean(direction_actual == direction_pred)
    
    # Erreur relative moyenne
    mape = np.mean(np.abs((Y_test - Y_pred) / Y_test)) * 100
    
    results = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'Directional_Accuracy': directional_accuracy,
        'nb_test_points': nb_test_points,
        'Y_test': Y_test,
        'Y_pred': Y_pred
    }
    
    print(f"\n=== RÉSULTATS DU TEST ===")
    print(f"Nombre de points de test: {nb_test_points}")
    print(f"MSE (Mean Squared Error): {mse:.6f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.6f}")
    print(f"MAE (Mean Absolute Error): {mae:.6f}")
    print(f"MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    print(f"Précision directionnelle: {directional_accuracy:.2%}")
    
    print(f"\nExemples de prédictions:")
    for i in range(min(5, nb_test_points)):
        print(f"  Réel: {Y_test[i]:.6f}, Prédit: {Y_pred[i]:.6f}, Erreur: {abs(Y_test[i] - Y_pred[i]):.6f}")
    
    return results

# Test du modèle sur les données restantes
if __name__ == "__main__":
    # Tester le modèle avec différentes tailles d'échantillons de test
    test_results = test_model(theta_hat, start_index=14099, nb_test_points=500)
    
    if test_results:
        # Analyse supplémentaire
        print(f"\n=== ANALYSE SUPPLÉMENTAIRE ===")
        print(f"Écart-type des erreurs: {np.std(test_results['Y_test'] - test_results['Y_pred']):.6f}")
        print(f"Corrélation entre valeurs réelles et prédites: {np.corrcoef(test_results['Y_test'], test_results['Y_pred'])[0,1]:.4f}")
        
        # Test avec moins de points pour voir la stabilité
        print(f"\n=== TEST AVEC MOINS DE POINTS ===")
        test_small = test_model(theta_hat, start_index=14099, nb_test_points=100)
        
        # Sauvegarde des résultats (optionnel)
        # np.savez('test_results.npz', **test_results)