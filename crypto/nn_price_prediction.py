import torch
import torch.nn as nn #pour faire des réseaux de neurones
import torch.optim as optim #contient les optimiseurs (SDG, Adam,...)
from torchvision import datasets, transforms #contient les biblitothèques connues de données.
from torch.utils.data import DataLoader ,TensorDataset #permet de charger les données par petit lots pour ne pas trop ralentir la machine.
import numpy as np
from sql_to_df import read_open
import pandas as pd

n = 14000

def fill_data(start_time, end_time, nb_of_points): 
    # Pour la régression linéaire, on va utiliser une fenêtre glissante
    # X[i] = 99 valeurs consécutives de prix d'ouverture
    # Y[i] = la valeur suivante (à prédire)
    
    # Récupérer toutes les données nécessaires
    data = read_open(start_time, end_time, nb_of_points)

    Y = np.zeros((n))
    X = np.zeros((n, 99))
    
    if len(data) < n + 99 + 1:  # On a besoin d'au moins 14100 points (14000 + 99 + 1)
        print(f"Pas assez de données: {len(data)} points disponibles")
        return
    
    # Extraire les prix d'ouverture
    prices = data['open'].values
    
    for i in range(n):
        # X[i] contient 99 prix consécutifs
        X[i] = prices[i:i+99]
        # Y[i] est le prix suivant (celui qu'on veut prédire)
        prix_final = prices[i+99]
        if prix_final > X[i][-1]:
            Y[i] = 1 #le prix monte
        elif prix_final == X[i][-1]:
            Y[i] = 0 #le prix stagne : il faudra changer car cela n'arrive jamais, par exemple en considérant que le prix stagne si il ne s'éloigne pas trop du prix d'avant           
        else :
            Y[i] = -1 #le prix descends
    return X,Y
    
    print(f"Données remplies: X.shape = {X.shape}, Y.shape = {Y.shape}")
    print(f"Exemple: X[0] = {X[0][:5]}... Y[0] = {Y[0]}")

def fill_data_to_tensor(start_time, end_time, nb_of_points):
    """Formate les données de test dans une dataframe DataLoader pour faciliter l'entraînement du réseau de neurones"""
    X,Y = fill_data(start_time, end_time, nb_of_points)
    # transformation des numpy arrays en tensor pytorch
    Xt  = torch.tensor(X, dtype=torch.float32)
    #print(Xt.shape) # -> torch.Size([14000, 99]) : 14000 "listes" de 99 variables chacunes
    Yt = torch.tensor(Y,dtype=torch.float32 )
    # on va maintenant stocker ces tenseurs dans une dataframe DataLoader, facilitant le traitement pour l'entraînement.
    train_dataset = TensorDataset(Xt, Yt)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    # A ce stade, nos données d'entraînement sont prêtes.
    return train_loader

def fill_data_test(start_time, end_time, nb_test_points):
    "Formate les données de test."
    # Récupérer les données de test pour la période spécifiée
    # On ajoute 100 points supplémentaires pour avoir de la marge
    data = read_open(start_time, end_time, nb_test_points + 100)
    
    if len(data) < 100:  # On a besoin d'au moins 100 points (99 + 1)
        print(f"Pas assez de données pour le test. Données disponibles: {len(data)}")
        return None
    
    prices = data['open'].values
    
    # Calculer le nombre réel de points de test possible
    max_test_points = len(prices) - 99
    actual_test_points = min(nb_test_points, max_test_points)
    
    if actual_test_points <= 0:
        print(f"Impossible de créer des données de test. Données disponibles: {len(prices)}")
        return None
    
    # Préparer les données de test
    X_test = np.zeros((actual_test_points, 99))
    Y_test = np.zeros(actual_test_points)
    
    for i in range(actual_test_points):
        X_test[i] = prices[i:i+99]
        Y_test[i] = prices[i+99]


class Nn_price_prediction(nn.Module): #la classe du réseau de neurones
    def __init__(self):
        super(Nn_price_prediction, self).__init__()
        # On peut commencer avec un petit réseau de 1 couche caché de 128 neurones
        self.fc1 = nn.Linear(99, 128)
        self.fc2 = nn.Linear(128, 3) # en sorti on a 3 valeurs : -1 : le prix descend, 0 le prix stagne, 1 le prix augmente.

    def forward(self, x):
        x = torch.relu(self.fc1(x)) # Relu sur la sortie de la première couche
        x = self.fc2(x)
        return x #fais passer le vecteur x dans les couches en appliquant les coefficients et la fonction relu
    
    def export_weights(self):
        """ exporter les poids dans un fichier csv pour ensuite les load pour ne pas reprendre l'entraînement de zéro."""
        pass
    def load_weight(self):
        """ fonction pour load les poids dans le réseau."""
        pass

def training_net(epochs, Net, train_loader):
    if not(isinstance(Net, Nn_price_prediction)):
        raise TypeError("Le réseau de neurones donnée en entrée n'est pas une instance de la bonne classe (Nn_price_prediction)")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #on précise quelle ressources de calcul on utilise (cuda pour la carte graphique, cpu pour le processeur)

    model = Net().to(device) #crée le modèle et envoie sur le bon périphérique de calcul
    criterion = nn.CrossEntropyLoss() #fonction de perte adapté à la classification multiclasse.
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train() #indique que l'on est en mode entraînement, certaines fonctionnalité sont différentes dans ce mode.
        running_loss = 0.0

        for prices_entry, labels in train_loader:
            prices_entry, labels = prices_entry.to(device), labels.to(device) #on récupère un batch d'immage et de labels, puis on les mets sur le bon periphérique de calcul.

            optimizer.zero_grad() #remet à zéro les gradients du batch précédent, pour ne pas qu'ils s'accumulent.
            outputs = model(prices_entry)
            loss = criterion(outputs, labels) # on calcule l'erreur entre la prédiction et le label. Attention, ce n'est pas juste un réel, c'est un tenseur contenant toute l'information nécessaire pour calculer les gradients à l'étape d'après.
            loss.backward() # calcul automatique de gradients pour la descente
            optimizer.step() #mise à jour des poids dans le réseau en suivant la descente du gradient.

            running_loss += loss.item() # on stocke la valeur scalaire des pertes pour les affichers ou les sotcker pour plus tard faire des statistiques.

    print(f"Époque {epoch+1}/{epochs}, perte = {running_loss/len(train_loader):.4f}")
    
def test_Nn(Net, test_loader):
    if not(isinstance(Net, Nn_price_prediction)):
        raise TypeError("Le réseau de neurones donnée en entrée n'est pas une instance de la bonne classe (Nn_price_prediction)")
    


if __name__ == '__main__':
    print("début de test")
    try :
        train_loader = fill_data_to_tensor("2024-01-01 00:00:00", "2025-12-31 23:59:59", 15000)
    except Exception as e:
        print("erreur : ", e)
    finally :
        print("fin de test")

