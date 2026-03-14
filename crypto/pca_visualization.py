from prepare_data_grb import normal_set, bootstrap_set
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # nécessaire pour le plot 3D

start_time = "2025-11-15 00:00:00"
end_time = "2025-12-04 17:20:00"
nb_points = 100000
X, Y = bootstrap_set(start_time, nb_points, end_time)

# PCA à 3 composantes
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)

# Afficher la variance expliquée par chaque composante
print("Variance expliquée par chaque composante :", pca.explained_variance_ratio_)
print("Variance totale expliquée (somme) :", pca.explained_variance_ratio_.sum())

# # Plot 3D
# fig = plt.figure(figsize=(10,8))
# ax = fig.add_subplot(111, projection='3d')
# scatter = ax.scatter(X_pca[:,0], X_pca[:,1], X_pca[:,2], c=Y.values.ravel(), cmap='coolwarm', alpha=0.7)
# ax.set_xlabel('PC1')
# ax.set_ylabel('PC2')
# ax.set_zlabel('PC3')
# ax.set_title('PCA 3D des samples')
# fig.colorbar(scatter, label='Label')
# plt.show()

# Visualisation 2D
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=Y.values.ravel(), cmap='coolwarm', alpha=0.7)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA 2D des samples')
plt.colorbar(label='Label')
plt.show()