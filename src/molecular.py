from typing import Optional
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data

ATOM_TYPES = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
BOND_TYPES = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}

def mol_from_smiles(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return mol

def atom_features(atom):
    z = atom.GetAtomicNum()
    onehot = [float(z == x) for x in ATOM_TYPES] + [float(z not in ATOM_TYPES)]
    return onehot + [
        atom.GetFormalCharge(), float(atom.GetIsAromatic()),
        atom.GetTotalNumHs(), float(atom.IsInRing()),
        atom.GetHybridization().real if hasattr(atom.GetHybridization(), "real") else int(atom.GetHybridization()),
    ]

def molecule_to_graph(smiles: str, y: Optional[float] = None):
    mol = mol_from_smiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges, attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = BOND_TYPES.get(bond.GetBondType(), 0)
        feat = [float(bt == k) for k in range(4)] + [
            float(bond.GetIsConjugated()), float(bond.IsInRing())
        ]
        edges.extend([[i, j], [j, i]])
        attrs.extend([feat, feat])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = torch.tensor([float(y)], dtype=torch.float)
    data.smiles = smiles
    return data

def morgan_fingerprint(smiles: str, n_bits=2048, radius=2):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr
