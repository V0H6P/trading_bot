from prepare_data import prepare_data
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # nécessaire pour le plot 3D

start_time = "2025-11-15 00:00:00"
nb_points = 1000
X, Y = prepare_data(start_time, nb_points)

# PCA à 3 composantes
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)

# Plot 3D
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(X_pca[:,0], X_pca[:,1], X_pca[:,2], c=Y.values.ravel(), cmap='coolwarm', alpha=0.7)
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('PC3')
ax.set_title('PCA 3D des samples')
fig.colorbar(scatter, label='Label')
plt.show()