import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://root:R5&DZag9T#@localhost:3306/crypto_db")
df = pd.read_sql("select timestamp, open from klines", con=engine)
print(df.head())