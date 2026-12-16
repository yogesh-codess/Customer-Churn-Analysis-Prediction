"""Download and normalize the public IBM Telco sample."""
from pathlib import Path
from urllib.request import urlopen
import pandas as pd

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DEFAULT_DATA = Path("data/telco_churn.csv")

def download(path=DEFAULT_DATA):
    path = Path(path)
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path

def load_data(path):
    frame = pd.read_csv(path)
    if "Churn" in frame:
        if frame["customerID"].duplicated().any():
            raise ValueError("Duplicate customer IDs")
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
        frame["Churned"] = frame.pop("Churn").map({"Yes": 1, "No": 0})
        frame = frame.drop(columns=["customerID"])
    return frame

if __name__ == "__main__":
    print(download())
