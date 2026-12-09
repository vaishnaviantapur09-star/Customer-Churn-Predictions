
import pandas as pd

def load_data():
    file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(file_path)
    return df

