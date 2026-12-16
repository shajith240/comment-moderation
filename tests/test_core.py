from moderation.data import split
import pandas as pd


def make_df():
    #just generating fake comments
    return pd.DataFrame({"text": ["x"] * 1000,"label" : [1] * 100 + [0] * 900})



def test_split_size_add_up():
    train, val, test = split(make_df())
    
    assert len(train) + len(val) + len(test) == 1000


def test_split_keeps_toxic_share():
    train, val, test = split(make_df())

    for part in (train,val,test):
        assert abs(part["label"].mean() - 0.10) < 0.01
        