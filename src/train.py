import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, accuracy_score
from torch_geometric.loader import DataLoader
from .molecular import molecule_to_graph
from .models import MolecularGNN

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--target-col", default="label")
    p.add_argument("--task", choices=["regression", "classification"], default="regression")
    p.add_argument("--model", choices=["gcn", "sage", "gin"], default="gin")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    df = pd.read_csv(args.data).dropna(subset=[args.smiles_col, args.target_col])
    graphs = []
    for s, y in zip(df[args.smiles_col], df[args.target_col]):
        g = molecule_to_graph(str(s), float(y))
        if g is not None and np.isfinite(float(y)):
            graphs.append(g)
    if len(graphs) < 20:
        raise ValueError(f"Only {len(graphs)} valid molecules. Need more data.")
    train, test = train_test_split(graphs, test_size=0.2, random_state=args.seed)
    train, val = train_test_split(train, test_size=0.1765, random_state=args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MolecularGNN(graphs[0].x.shape[1], architecture=args.model,
                         task=args.task).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss() if args.task == "classification" else torch.nn.MSELoss()
    best_val = float("inf")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device); optimizer.zero_grad()
            pred = model(batch).view(-1); target = batch.y.view(-1)
            loss = loss_fn(pred, target); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval(); losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                losses.append(loss_fn(model(batch).view(-1), batch.y.view(-1)).item())
        score = float(np.mean(losses))
        print(f"epoch={epoch:03d} val_loss={score:.5f}")
        if score < best_val:
            best_val = score
            torch.save({"state_dict": model.state_dict(), "in_channels": graphs[0].x.shape[1],
                        "architecture": args.model, "task": args.task}, out / "gnn_model.pt")

    ckpt = torch.load(out / "gnn_model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            raw = model(batch).view(-1)
            pred = torch.sigmoid(raw) if args.task == "classification" else raw
            ps.extend(pred.cpu().numpy()); ys.extend(batch.y.view(-1).cpu().numpy())
    if args.task == "regression":
        metrics = {"rmse": mean_squared_error(ys, ps) ** 0.5,
                   "mae": mean_absolute_error(ys, ps), "r2": r2_score(ys, ps)}
    else:
        metrics = {"accuracy_at_0.5": accuracy_score(ys, np.array(ps) >= .5)}
        try: metrics["roc_auc"] = roc_auc_score(ys, ps)
        except ValueError: metrics["roc_auc"] = None
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Test metrics:", metrics)

if __name__ == "__main__":
    main()
