import xgboost as xgb
from prepare_data_grb import preprocess
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sql_to_df import sql_to_df_between_2_date_OHLCVT
start_time = "2024-09-01 00:00:00"
end_time = "2026-01-10 00:00:00"
start_time_test = "2026-01-11 00:00:00"
end_time_test = "2026-02-10 00:00:00"

df = sql_to_df_between_2_date_OHLCVT(start_time, end_time)
df = preprocess(df)
Y_train = df["target"]
X_train = df.drop(columns=["target"])

df_test = sql_to_df_between_2_date_OHLCVT(start_time_test, end_time_test)
df_test = preprocess(df_test)
Y_test = df_test["target"]
X_test = df_test.drop(columns=["target"])

p_0_test = -(Y_test.abs().sum() - len(Y_test))/len(Y_test) # Proportion de 0 dans les targets.
p_m1_test = len(Y_test[Y_test<0])/len(Y_test) # Proportion de -1 dans les targets.
p_1_test = len(Y_test[Y_test>0])/len(Y_test) 
# %% XGBoost

# model = xgb.XGBClassifier(n_estimators=300, max_depth=2, eval_metric="logloss")
# model.fit(X_train, Y_train)

# # Accuracy sur le train:
# Y_pred_train = model.predict(X_train)
# accuracy_train = accuracy_score(Y_train, Y_pred_train)

# # Accuracy sur le test
# Y_pred = model.predict(X_test)
# accuracy = accuracy_score(Y_test, Y_pred)

# print("Accuracy du modèle XGBoost sur le train :", accuracy_train)
# print("Accuracy du modèle XGBoost :", accuracy)

# %% LightGBM
# import lightgbm as lgb 
# lgb_model = lgb.LGBMClassifier(n_estimators=300, max_depth=2)
# lgb_model.fit(X_train, Y_train)

# # Accuracy sur le train:
# Y_pred_train_lgb = lgb_model.predict(X_train)
# accuracy_train_lgb = accuracy_score(Y_train, Y_pred_train_lgb)

# Y_pred_lgb = lgb_model.predict(X_test)
# accuracy_lgb = accuracy_score(Y_test, Y_pred_lgb)
# print("Accuracy du modèle LightGBM sur le train :", accuracy_train_lgb)
# print("Accuracy du modèle LightGBM :", accuracy_lgb)

# %% CatBoost
from catboost import CatBoostClassifier
cat_model = CatBoostClassifier(iterations=300, depth=2, verbose=0, loss_function="MultiClass", class_weights={-1:1, 0:2, 1 : 2})
cat_model.fit(X_train, Y_train)

#Accuracy sur le train:
Y_pred_train_cat = cat_model.predict(X_train)
accuracy_train_cat = accuracy_score(Y_train, Y_pred_train_cat)

Y_pred_cat = cat_model.predict(X_test)
p_0_pred = (Y_pred_cat.shape[0]-np.abs(Y_pred_cat).sum())/Y_pred_cat.shape[0]
p_1_pred = len(Y_pred_cat[Y_pred_cat>0])/Y_pred_cat.shape[0]
p_m1_pred = len(Y_pred_cat[Y_pred_cat<0])/Y_pred_cat.shape[0]
accuracy_cat = accuracy_score(Y_test, Y_pred_cat)

# # Les features les plus importantes selon CatBoost
# importances_cat = cat_model.get_feature_importance()
# features_name_cat = X_train.columns
# feature_importance_cat = pd.DataFrame({'Feature': features_name_cat, 'Importance': importances_cat})
# feature_importance_cat.sort_values(by='Importance', ascending=False, inplace=True)
# print("Feature importance selon CatBoost :", feature_importance_cat.head(15))

print("Accuracy du modèle CatBoost sur le train :", accuracy_train_cat)
print("Accuracy du modèle CatBoost :", accuracy_cat)
print(f"test :-1 : {p_m1_test}, 0 : {p_0_test}, 1 : {p_1_test}")
print(f"prediction : -1 : {p_m1_pred}, 0 : {p_0_pred}, 1 : {p_1_pred}")