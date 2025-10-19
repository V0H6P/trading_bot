import pandas as pd
from sqlalchemy import create_engine
import torch

engine = create_engine("mysql+pymysql://root:R5&DZag9T#@localhost:3306/crypto_db")
df = pd.read_sql("select * from klines", con=engine)
print(df["timestamp"])

def read_open(nb_of_hours, timestamp):
    return pd.read_sql("select open from")

# peut on transformer un df pandas en un tensor pytorch ?
try :
    df = torch.tensor(df)
except Exception as e:
    print("Erreur lors de la conversion : ", e)
# Non pas directement !