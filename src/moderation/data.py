import pandas as pd
from sklearn.model_selection import train_test_split

def load(path):
    df = pd.read_parquet(path, columns=["text", "toxicity"])
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    df["label"] = (df["toxicity"] >= 0.5).astype(int)
    return df[["text", "label"]].reset_index(drop=True)

def split(df,seed=42):
    train, rest = train_test_split(
        df,test_size=0.30,stratify=df["label"],random_state=seed
    )

    val,test = train_test_split(
        rest,test_size=0.50,stratify=rest["label"],random_state=seed
    )

    return(
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )