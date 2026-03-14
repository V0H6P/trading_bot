# On va utiliser des kernels svm pour les algo faibles.

import xgboost as xgb
from sklearn import svm
from prepare_data_grb import bootstrap_set, labelize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sql_to_df import sql_to_df_between_2_date
start_time = "2025-11-15 00:00:00"
end_time = "2025-12-04 17:20:00"
nb_points = 28000

# %% : Random forest et on prend la moyenne uniforme des résultats.

# nb_weak_decider = 10
# weak_decider = []
# for i in range(nb_weak_decider):
#     print(f"début du train pour le weak decider numéro {i}")
#     X, Y = bootstrap_set(start_time, nb_points, end_time)
#     scalerX = StandardScaler()
#     X_s = scalerX.fit_transform(X)
#     Y_c = Y.values.ravel()

#     X_train, X_test, Y_train, Y_test = train_test_split(X_s, Y_c, test_size=0.3)
#     clf = svm.SVC(kernel='sigmoid', coef0=0)
#     clf.fit(X_train, Y_train)
#     weak_decider.append(clf)
#     Y_pred = clf.predict(X_test)

#     print(f"Accuracy sur le test {i} :", accuracy_score(Y_test, Y_pred))


# def predict_rf(X, weak_classifiers):
#     liste_resultat = [clf.predict(X) for clf in weak_classifiers]
#     resultat_array = np.array(liste_resultat)
#     moyenne = np.mean(resultat_array, axis=0)
#     prediction_finale = moyenne.astype(int)
#     return prediction_finale


# X_test, Y_test = bootstrap_set(start_time, nb_points, end_time)
# print(f"Accuracy du random forest :", accuracy_score(Y_test, predict_rf(X_test, weak_decider)))

# %% Ici on teste adaboost
# print("Adaboost avec des arbres de décision")
# # Exemple d'utilisation avec DecisionTreeClassifier comme base
# X, Y = bootstrap_set(start_time, nb_points, end_time)
# scalerX = StandardScaler()
# X_s = scalerX.fit_transform(X)
# Y_c = Y.values.ravel()

# X_train, X_test, Y_train, Y_test = train_test_split(X_s, Y_c, test_size=0.3)

# # Adaboost avec des arbres de décision faibles
# base_clf = DecisionTreeClassifier(max_depth=1)
# ada_clf = AdaBoostClassifier(estimator=base_clf, n_estimators=5000)
# ada_clf.fit(X_train, Y_train)
# Y_pred = ada_clf.predict(X_test)

# print("Accuracy Adaboost :", accuracy_score(Y_test, Y_pred))

# %% ici on test XG boost

# Préparation des données
X, Y = labelize(sql_to_df_between_2_date(start_time, "2026-02-10 00:00:00"))
scalerX = StandardScaler()
X_s = scalerX.fit_transform(X)
Y_c = Y.values.ravel()

X_train, X_test, Y_train, Y_test = train_test_split(X_s, Y_c, test_size=0.3)

print("Début fit")
# Création et entraînement du modèle XGBoost
xgb_clf = xgb.XGBClassifier(eval_metric='logloss', n_estimators=200)
xgb_clf.fit(X_train, Y_train)

print("Test :")
# Prédiction et évaluation
Y_pred = xgb_clf.predict(X_test)
print("Accuracy XGBoost :", accuracy_score(Y_test, Y_pred))