import argparse
from pathlib import Path
import pandas as pd
from rdkit import Chem
p=argparse.ArgumentParser()
p.add_argument("--input",required=True); p.add_argument("--output",required=True)
p.add_argument("--smiles-col",default="smiles"); p.add_argument("--target-col",default="label")
a=p.parse_args()
df=pd.read_csv(a.input).dropna(subset=[a.smiles_col,a.target_col]).copy()
df[a.smiles_col]=df[a.smiles_col].astype(str).str.strip()
df=df[df[a.smiles_col].map(lambda s: Chem.MolFromSmiles(s) is not None)]
df=df.drop_duplicates(subset=[a.smiles_col])
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
df.rename(columns={a.smiles_col:"smiles",a.target_col:"label"}).to_csv(a.output,index=False)
print(f"Saved {len(df)} valid unique molecules to {a.output}")
