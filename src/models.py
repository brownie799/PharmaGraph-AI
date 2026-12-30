import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GINConv, global_mean_pool, global_max_pool

class MolecularGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, num_layers=4,
                 architecture="gin", dropout=0.2, task="regression", out_channels=1):
        super().__init__()
        self.architecture = architecture.lower()
        self.task = task
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for layer in range(num_layers):
            in_dim = in_channels if layer == 0 else hidden_channels
            if self.architecture == "gcn":
                conv = GCNConv(in_dim, hidden_channels)
            elif self.architecture in ("sage", "graphsage"):
                conv = SAGEConv(in_dim, hidden_channels)
            elif self.architecture == "gin":
                mlp = nn.Sequential(nn.Linear(in_dim, hidden_channels), nn.ReLU(),
                                    nn.Linear(hidden_channels, hidden_channels))
                conv = GINConv(mlp)
            else:
                raise ValueError("architecture must be gcn, sage, or gin")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_channels))
        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, batch):
        x, edge_index, batch_index = batch.x, batch.edge_index, batch.batch
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = torch.cat([global_mean_pool(x, batch_index),
                            global_max_pool(x, batch_index)], dim=1)
        return self.head(pooled)
