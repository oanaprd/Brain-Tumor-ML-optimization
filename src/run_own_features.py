import numpy as np, cv2, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from src.common import report

LEVELS = 32
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
COLS = ["mean", "var", "std", "entropy", "skew", "kurt"] + PROPS

def feats(path, size):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if size != g.shape[0]:
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    f = g.astype(np.float64)
    h = np.bincount(g.ravel(), minlength=256) / g.size; h = h[h > 0]
    out = [f.mean(), f.var(), f.std(), -(h * np.log2(h)).sum(),
           skew(f.ravel()), kurtosis(f.ravel())]
    q = (g // (256 // LEVELS)).astype(np.uint8)
    glcm = graycomatrix(q, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], LEVELS,
                        symmetric=True, normed=True)
    out += [graycoprops(glcm, p).mean() for p in PROPS]
    return np.nan_to_num(out)

for size in [240, 64]:
    data = {}
    for split in ["train", "val"]:
        d = pd.read_csv(f"splits/{split}.csv")
        X = np.array(Parallel(n_jobs=-1)(delayed(feats)(p, size) for p in d["path"]))
        data[split] = (pd.DataFrame(X, columns=COLS), d["Class"].values)
        pd.concat([data[split][0], d[["Class"]]], axis=1).to_csv(
            f"results/ownfeat_{size}_{split}.csv", index=False)
    (Xtr, ytr), (Xva, yva) = data["train"], data["val"]
    g = GridSearchCV(make_pipeline(StandardScaler(), SVC(probability=True)),
                     {"svc__C": [1, 10, 100, 1000], "svc__gamma": ["scale", 0.01, 0.1]},
                     cv=5, n_jobs=-1).fit(Xtr, ytr)
    print(f"\n=== own features @ {size}x{size} ===", g.best_params_)
    print(report(yva, g.predict(Xva), g.predict_proba(Xva)[:, 1]))
    print("support vectors:", g.best_estimator_["svc"].n_support_.sum())
