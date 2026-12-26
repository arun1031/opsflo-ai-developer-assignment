import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Machine failure"
# UDI / Product ID are identifiers. The five failure-mode flags define the target (leakage).
DROP = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

def load_data(path):
    df = pd.read_csv(path).drop_duplicates()
    return df.drop(columns=DROP)

def build_preprocessor(columns):
    numeric = [c for c in columns if c != "Type"]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
