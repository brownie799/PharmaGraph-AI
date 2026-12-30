import argparse, subprocess, os
from pathlib import Path
import pandas as pd

def dock_one(vina, receptor, ligand, out_dir, center, size, exhaustiveness=8, energy_range=3):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    pose=out_dir/(Path(ligand).stem+"_out.pdbqt")
    log=out_dir/(Path(ligand).stem+".log")
    cmd=[vina,"--receptor",str(receptor),"--ligand",str(ligand),
         "--center_x",str(center[0]),"--center_y",str(center[1]),"--center_z",str(center[2]),
         "--size_x",str(size[0]),"--size_y",str(size[1]),"--size_z",str(size[2]),
         "--exhaustiveness",str(exhaustiveness),"--energy_range",str(energy_range),
         "--out",str(pose),"--log",str(log)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    if result.returncode:
        return {"ligand":Path(ligand).name,"status":"failed","error":result.stderr[-1000:]}
    # Parse best-mode affinity from Vina log table.
    affinity=None
    for line in log.read_text(errors="ignore").splitlines():
        parts=line.split()
        if len(parts)>=2 and parts[0]=="1":
            try: affinity=float(parts[1]); break
            except ValueError: pass
    return {"ligand":Path(ligand).name,"status":"ok","best_affinity_kcal_mol":affinity,
            "pose":str(pose)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--receptor",required=True); p.add_argument("--ligands",required=True)
    p.add_argument("--out",default="artifacts/docking")
    p.add_argument("--center",nargs=3,type=float,required=True)
    p.add_argument("--size",nargs=3,type=float,default=[22,22,22])
    p.add_argument("--exhaustiveness",type=int,default=8)
    a=p.parse_args()
    vina=os.getenv("VINA_EXE","vina")
    ligands=sorted(Path(a.ligands).glob("*.pdbqt"))
    if not ligands: raise FileNotFoundError("No ligand .pdbqt files found")
    rows=[dock_one(vina,a.receptor,str(l),a.out,a.center,a.size,a.exhaustiveness) for l in ligands]
    df=pd.DataFrame(rows); df.to_csv(Path(a.out)/"docking_results.csv",index=False)
    print(df.sort_values("best_affinity_kcal_mol",na_position="last").to_string(index=False))
if __name__=="__main__": main()
