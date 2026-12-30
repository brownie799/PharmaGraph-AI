"""Fetch activity records for a ChEMBL target. Curate endpoint/assay before modelling."""
import argparse, requests, pandas as pd
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--target",required=True,help="ChEMBL target ID, e.g. CHEMBL203")
p.add_argument("--output",required=True); p.add_argument("--limit",type=int,default=1000)
a=p.parse_args()
url="https://www.ebi.ac.uk/chembl/api/data/activity.json"
params={"target_chembl_id":a.target,"limit":min(a.limit,1000),
        "standard_type__in":"IC50,Ki,Kd,EC50","standard_relation":"="}
rows=[]; offset=0
while len(rows)<a.limit:
    params["offset"]=offset
    r=requests.get(url,params=params,timeout=40); r.raise_for_status()
    payload=r.json(); batch=payload.get("activities",[])
    if not batch: break
    for x in batch:
        if x.get("canonical_smiles") and x.get("standard_value") is not None:
            rows.append({"smiles":x["canonical_smiles"],"standard_value":x["standard_value"],
                         "standard_units":x.get("standard_units"),"standard_type":x.get("standard_type"),
                         "assay_chembl_id":x.get("assay_chembl_id"),
                         "pchembl_value":x.get("pchembl_value"),
                         "target_chembl_id":x.get("target_chembl_id")})
    offset += len(batch)
    if len(batch)<params["limit"]: break
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(a.output,index=False)
print(f"Fetched {len(rows)} records. Harmonise units and select assays before training.")
