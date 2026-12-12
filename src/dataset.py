"""Fashion-MNIST subset and leakage-safe train/test split."""
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import torch

CLASS_IDS = (0, 1, 7)
CLASS_NAMES = {0: "T-shirt/top", 1: "Trouser", 7: "Sneaker"}

def get_datasets(root="./data", download=True, max_train_images=20000, test_fraction=0.1, seed=42):
    """Return disjoint train/test subsets from the official Fashion-MNIST train split.

    Official test images remain untouched. Training is capped, class-balanced, and
    split deterministically into fitting and validation subsets.
    """
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    raw_train = datasets.FashionMNIST(root, train=True, download=download, transform=transform)
    official_test = datasets.FashionMNIST(root, train=False, download=download, transform=transform)
    labels = raw_train.targets
    per_class = max_train_images // len(CLASS_IDS)
    gen = torch.Generator().manual_seed(seed)
    chosen = []
    for cls in CLASS_IDS:
        ids = torch.where(labels == cls)[0]
        ids = ids[torch.randperm(len(ids), generator=gen)[:per_class]]
        chosen.extend(ids.tolist())
    chosen = torch.tensor(chosen)[torch.randperm(len(chosen), generator=gen)].tolist()
    n_val = max(1, int(len(chosen) * test_fraction))
    train = Subset(raw_train, chosen[n_val:])
    validation = Subset(raw_train, chosen[:n_val])
    test_ids = torch.where(torch.isin(official_test.targets, torch.tensor(CLASS_IDS)))[0].tolist()
    test = Subset(official_test, test_ids)
    return train, validation, test

def make_loaders(root="./data", batch_size=128, num_workers=2, **kwargs):
    train, validation, test = get_datasets(root=root, **kwargs)
    return tuple(DataLoader(ds, batch_size=batch_size, shuffle=(i == 0), num_workers=num_workers,
                            pin_memory=torch.cuda.is_available()) for i, ds in enumerate((train, validation, test)))
