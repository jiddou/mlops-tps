from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


def split():
    x, y = load_breast_cancer(return_X_y=True)
    return train_test_split(x, y, stratify=y, random_state=42, test_size=0.2)


def train():
    x, test, y, truth = split()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(x, y)
    pred = model.predict(test)
    return model, dict(accuracy=accuracy_score(truth, pred), f1=f1_score(truth, pred))
