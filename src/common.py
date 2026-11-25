import copy, random
import cv2, numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score

SIZE = 64
dev = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

class MRIDataset(Dataset):
    def __init__(self, csv, augment=False):
        self.df = pd.read_csv(csv); self.augment = augment
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if self.augment:
            if np.random.rand() < 0.5: img = cv2.flip(img, 1)
            M = cv2.getRotationMatrix2D((SIZE/2, SIZE/2), np.random.uniform(-10, 10), 1.0)
            img = cv2.warpAffine(img, M, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
        x = torch.from_numpy(img).float().div(255.).unsqueeze(0)
        return x, int(r["Class"])

def get_loaders(batch=64, workers=2):
    return {k: DataLoader(MRIDataset(f"splits/{k}.csv", augment=(k == "train")),
                          batch_size=batch, shuffle=(k == "train"),
                          num_workers=workers)
            for k in ["train", "val", "test"]}

class SmallCNN(nn.Module):
    def __init__(self, c=(16, 32, 64), n_classes=2):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=0, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, c[0]), blk(c[0], c[1]), blk(c[1], c[2]))
        self.head = nn.Sequential(nn.Flatten(), nn.LazyLinear(64), nn.ReLU(),
                                  nn.Linear(64, n_classes))
    def forward(self, x): return self.head(self.f(x))

def evaluate(model, loader):
    model.eval().to(dev); ys, ps, pr = [], [], []
    with torch.no_grad():
        for x, y in loader:
            p = F.softmax(model(x.to(dev)), 1).cpu()
            ys += y.tolist(); ps += p.argmax(1).tolist(); pr += p[:, 1].tolist()
    return np.array(ys), np.array(ps), np.array(pr)

def fit(model, loaders, epochs=40, lr=1e-3):
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_w = 0, None
    for ep in range(epochs):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); F.cross_entropy(model(x), y).backward(); opt.step()
        sched.step()
        y, p, _ = evaluate(model, loaders["val"]); acc = (y == p).mean()
        if acc > best: best, best_w = acc, copy.deepcopy(model.state_dict())
        print(f"ep{ep:02d} val_acc={acc:.4f}")
    model.load_state_dict(best_w); return model

def report(y, p, prob):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return dict(acc=(tp + tn) / len(y), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), precision=tp / (tp + fp),
                f1=f1_score(y, p), auc=roc_auc_score(y, prob))
