import pandas as pd
from sqlalchemy import create_engine
import torch

engine = create_engine("mysql+pymysql://root:R5&DZag9T#@localhost:3306/crypto_db")
#df = pd.read_sql("select * from klines order by timestamp", con=engine)
#print(df)

# Nouvelle fonction pour lire les prix d'ouverture par ordre croissant du temps
# en donnant un intervalle de temps et un nombre de points
def read_open(start_time, end_time, nb_of_points=100):
    query = f"select open, timestamp from klines where timestamp between '{start_time}' and '{end_time}' order by timestamp limit {nb_of_points};"
    return pd.read_sql(query, con=engine)


#print(read_open( "2025-11-15 00:00:00", "2025-11-16 00:00:00", 10))

# peut on transformer un df pandas en un tensor pytorch ?
# try :
#     df = torch.tensor(df)
# except Exception as e:
#     print("Erreur lors de la conversion : ", e)
# Non pas directement !