import argparse
import pandas as pd
from .filtering import filter_dataframe

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    a=p.parse_args()
    df=pd.read_csv(a.input)
    if "smiles" not in df: raise ValueError("Input CSV must contain a smiles column")
    result=filter_dataframe(df)
    result.to_csv(a.output,index=False)
    print(f"Retained {len(result)} / {len(df)} molecules -> {a.output}")
if __name__=="__main__": main()
