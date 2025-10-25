import torch
from sympy.stats.rv import probability

from tqdm import tqdm
from sklearn import metrics
from _dataset import _load_dataset
from _utils import  _prediction
from torch.utils.data import  DataLoader

class SantanderNeuralNetwork(torch.nn.Module):
    def __init__(self,
            in_features: int = None,
            out_features: int = None,
            hidden_units: int = None,
            batch_size: int = None
    ):
        self.in_features: int = in_features
        self.out_features: int = out_features
        self.hidden_units: int = hidden_units
        self.batch_size: int = batch_size

        super(SantanderNeuralNetwork, self).__init__()
        self.sequence = torch.nn.Sequential(
            torch.nn.BatchNorm1d(self.in_features),
            torch.nn.Linear(self.in_features,
                            self.hidden_units),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(self.hidden_units, self.out_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.sequence(x)).view(-1)

DEVICE = "mps" if torch.mps.is_available() else "cpu"

model = SantanderNeuralNetwork(in_features = 200, out_features = 1, hidden_units = 64).to(DEVICE)

train_data, train_label, test_data, test_ids = _load_dataset(device = DEVICE)
train_loader = DataLoader(train_data, batch_size = 1024, shuffle = True)
label_loader = DataLoader(train_label, batch_size = 1024, shuffle = True)
test_loader = DataLoader(test_data, batch_size = 1024, shuffle = True)

epochs = 100

loss_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(params = model.parameters(), lr = 2e-3, weight_decay = 1e-4)

for epoch in range(epochs):
    probabilities, true = _prediction(label_loader, model, DEVICE)
    print(f"VALIDATION ROC: {metrics.roc_auc_score(true, probabilities)}")
    for batch_idx, (data, target) in enumerate(train_loader):
        scores = model(data)

        loss = loss_fn(scores, target)
        optimizer.zero_grad()

        loss.backward()
        optimizer.step()