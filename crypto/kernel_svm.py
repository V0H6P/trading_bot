from sklearn import svm
from prepare_data_grb import bootstrap_set
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

start_time = "2025-11-15 00:00:00"
end_time = "2025-12-04 17:20:00"
nb_points = 10000
X, Y = bootstrap_set(start_time, nb_points, end_time)
scalerX = StandardScaler()
X_s = scalerX.fit_transform(X)
Y_c = Y.values.ravel()

X_train, X_test, Y_train, Y_test = train_test_split(X_s, Y_c, test_size=0.3, random_state=42)
clf = svm.SVC(kernel='sigmoid', coef0=0)
clf.fit(X_train, Y_train)

Y_pred = clf.predict(X_test)

print("Accuracy sur le test :", accuracy_score(Y_test, Y_pred))





















# ============================= Plot des decision boundaries ============================================

# # Réduction de dimension à 2D
# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X_s)

# # Entraînement du SVM sur les données réduites
# clf = svm.SVC(kernel='rbf', gamma='auto')
# clf.fit(X_pca, Y_c)

# # Plot des points
# plt.figure(figsize=(8,6))
# plt.scatter(X_pca[:, 0], X_pca[:, 1], c=Y_c, cmap='coolwarm', s=30, edgecolors='k', alpha=0.7)

# # Création d'une grille pour les frontières de décision
# x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
# y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
# xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
# Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
# Z = Z.reshape(xx.shape)

# # Affichage des frontières de décision
# plt.contourf(xx, yy, Z, alpha=0.2, cmap='coolwarm')
# plt.xlabel('PC1')
# plt.ylabel('PC2')
# plt.title('SVM Decision Boundary (PCA 2D)')
# plt.colorbar(label='Label')
# plt.show()