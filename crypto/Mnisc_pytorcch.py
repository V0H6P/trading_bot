# %% Imports utiles
import torch
import torch.nn as nn #pour faire des réseaux de neurones
import torch.optim as optim #contient les optimiseurs (SDG, Adam,...)
from torchvision import datasets, transforms #contient les biblitothèques connues de données.
from torch.utils.data import DataLoader #permet de charger les données par petit lots pour ne pas trop ralentir la machine.
# %% Charger et préparer les données

transform = transforms.Compose([ #permet de faire plusieurs transformation à la chaîne : ici : totensor et ensuite normalize
    transforms.ToTensor(), #transforme une image PIL en tenseur
    transforms.Normalize((0.5,), (0.5,)) #transforme les données de [0,1] en [-1, 1], qui accélère la vitesse de convergence.
])

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True) #récupération des données puis stockage dans ./data.
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
# root : chemin ou sera stocké les données, train : indique que l'on charge les données d'entraînement, transform = transform, on applique les transformation, download = true, télécharge les données si elles sont pas dispo.

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
# On traite les données : batch_size=64 : on sépare le dataset en lot de 64 images, shuffle : l'ordre des données est modifié à chaque itérations d'entraînement (époque) pour ne pas que le modèle retienne un ordre fixe.
# %% Gestion du réseau de neurones.

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(28*28, 128) #créer une couche de neurones pleinement connecté, ici entre 28*28 et 128 neurones (entre l'entrée et la couche secondaire)
        self.fc2 = nn.Linear(128, 10) #liaison entre la couche secondaire et la sortie (1 neurone par possibilité)

    def forward(self, x): #fonction qui dicte les calcules à faire sur les données à travers les couches.
        x = x.view((-1, 28*28)) # applatit l'image en un vecteur 784. Le -1 indique que c'est python qui trouve la bonne taille.
        x = torch.relu(self.fc1(x)) # Relu sur la sortie de la première couche
        x = self.fc2(x)
        return x

# %% configurer le modèle 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #on précise quelle ressources de calcul on utilise (cuda pour la carte graphique, cpu pour le processeur)

model = Net().to(device) #crée le modèle et envoie sur le bon périphérique de calcul
criterion = nn.CrossEntropyLoss() #fonction de perte adapté à la classification multiclasse.
optimizer = optim.Adam(model.parameters(), lr=0.001) # optimiseur, qui ajuste le poids du modèle pour réduire les pertes. lr = learning rate.

# %% Entraînement du modèle

epochs = 5 #nombre de fois que l'on passe en entier sur la base d'entraînement.

for epoch in range(epochs):
    model.train() #indique que l'on est en mode entraînement, certaines fonctionnalité sont différentes dans ce mode.
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device) #on récupère un batch d'immage et de labels, puis on les mets sur le bon periphérique de calcul.

        optimizer.zero_grad() #remet à zéro les gradients du batch précédent, pour ne pas qu'ils s'accumulent.
        outputs = model(images) # on fait passer les images dans le réseau de neurones
        loss = criterion(outputs, labels) # on calcule l'erreur entre la prédiction et le label. Attention, ce n'est pas juste un réel, c'est un tenseur contenant toute l'information nécessaire pour calculer les gradients à l'étape d'après.
        loss.backward() # calcul automatique de gradients pour la descente
        optimizer.step() #mise à jour des poids dans le réseau en suivant la descente du gradient.

        running_loss += loss.item() # on stocke la valeur scalaire des pertes pour les affichers ou les sotcker pour plus tard faire des statistiques.

    print(f"Époque {epoch+1}/{epochs}, perte = {running_loss/len(train_loader):.4f}")

# %% Evaluation sur les données de test :

model.eval() #on précise que l'on passe en mode évaluation
correct = 0
total = 0

with torch.no_grad(): #désactive le calcul des gradients pour consomer moins de mémoire et aller plus vite
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images) #c'est un tenseur qui contient pour chaque image du batch de 64 images une liste avec les scores sur les neurones de sorties
        _, predicted = torch.max(outputs.data, 1) #la fonction renvoie le tuple (valeur maximale, indice de la valeur maximale), le 1 veut dire que l'on regarde les maxs par ligne, donc par image. On pourrait si on voulait regarder les max par colonne, pour comparer les prédictions entre les images.
        total += labels.size(0)
        correct += (predicted == labels).sum().item() #compare le résultat à la réalité et compte le nombre de bonnes réponses.

print(f"Précision sur le test : {100 * correct / total:.2f}%")
