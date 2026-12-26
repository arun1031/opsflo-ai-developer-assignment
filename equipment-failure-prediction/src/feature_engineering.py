import numpy as np

def add_features(df):
    """Row-wise features from sensor values only (never from the target)."""
    df = df.copy()
    df["temperature_difference"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["power_W"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    df["wear_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df
