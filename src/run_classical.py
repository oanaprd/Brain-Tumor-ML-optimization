import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

feat = ["Mean","Variance","Standard Deviation","Entropy","Skewness","Kurtosis",
        "Contrast","Energy","ASM","Homogeneity","Dissimilarity","Correlation"]
tr, va = pd.read_csv("splits/train.csv"), pd.read_csv("splits/val.csv")

svm = GridSearchCV(make_pipeline(StandardScaler(), SVC(probability=True)),
                   {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]},
                   cv=5, n_jobs=-1).fit(tr[feat], tr["Class"])
rf = GridSearchCV(RandomForestClassifier(random_state=42),
                  {"n_estimators": [50, 100, 200], "max_depth": [None, 8, 16]},
                  cv=5, n_jobs=-1).fit(tr[feat], tr["Class"])
for n, g in [("SVM", svm), ("RF", rf)]:
    print(n, g.best_params_, "val acc:", g.score(va[feat], va["Class"]))
print("n support vectors:", svm.best_estimator_["svc"].n_support_.sum())
from src.common import report
for n, g in [("SVM", svm), ("RF", rf)]:
    y = va["Class"].values
    print(n, report(y, g.predict(va[feat]), g.predict_proba(va[feat])[:, 1]))
