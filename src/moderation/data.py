import pandas as pd


def load(path):
    df = pd.read_parquet(path, columns=["text", "toxicity"])
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    df["label"] = (df["toxicity"] >= 0.5).astype(int)
    return df[["text", "label"]].reset_index(drop=True)