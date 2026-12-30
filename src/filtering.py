import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

def pains_catalog():
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
    return FilterCatalog(params)

def evaluate_smiles(smiles, catalog=None):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return {"valid": False}
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    q = QED.qed(mol)
    pains_hit = False
    if catalog is not None:
        pains_hit = catalog.HasMatch(mol)
    lipinski_violations = sum([mw >= 500, logp >= 5, hbd >= 5, hba >= 10])
    return {"valid": True, "mw": mw, "logp": logp, "hbd": hbd, "hba": hba,
            "qed": q, "lipinski_violations": int(lipinski_violations),
            "pains_alert": bool(pains_hit),
            "passes_lipinski": lipinski_violations <= 1}

def filter_dataframe(df):
    catalog = pains_catalog()
    rows=[]
    for _, row in df.iterrows():
        result=evaluate_smiles(row["smiles"],catalog)
        rows.append({**row.to_dict(),**result})
    out=pd.DataFrame(rows)
    return out[(out.valid==True)&(out.passes_lipinski==True)&(~out.pains_alert)].copy()
