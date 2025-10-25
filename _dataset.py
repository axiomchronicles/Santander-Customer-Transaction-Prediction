
import polars as pl
import pathlib
import torch

from math import  ceil

from torch import dtype
from torch.utils.data import TensorDataset
from torch.utils.data.dataset import  random_split

path = pathlib.Path("../neural_network_learning/datasets/santander")


def _load_dataset(self, device: torch.Device):
    ## Training Dataset
    train = pl.read_csv(path / 'train.csv')
    X = train.drop(['ID_ode', 'target'], axis = 1) # Feature :: 01
    y = train['target'] # Label :: 01

    X_tensor = torch.tensor(X, dtype = torch.float32, device = device)
    y_tensor = torch.tensor(y, dtype = torch.float32, device = device)
    tensor_dataset = TensorDataset(X_tensor, y_tensor)

    train_data, train_label = random_split(tensor_dataset, [
        ceil(0.8 * len(tensor_dataset), ceil(0.2 * len(tensor_dataset)))
    ])

    ## Testing Dataset
    test = pl.read_csv(path / 'test.csv')
    test_ids = test["ID_code"]

    X_test = test.drop(['ID_Code', 'target'], axis = 1)
    y_test = test['target']

    X_test_tensor = torch.tensor(X_test, dtype = torch.float32, device = device)
    y_test_tensor = torch.tensor(y_test, dtype = torch.float32, device = device)
    test_tensor_ds = TensorDataset(X_test_tensor, y_test_tensor)

    return (
        train_data, train_label, test_tensor_ds, test_ids
    )
