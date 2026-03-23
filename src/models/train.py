import mlflow
import mlflow.sklearn
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

def train(X, y):
    with mlflow.start_run():

        model = XGBClassifier(scale_pos_weight=50)
        model.fit(X, y)

        preds = model.predict_proba(X)[:,1]
        auc = roc_auc_score(y, preds)

        mlflow.log_metric("auc", auc)
        mlflow.sklearn.log_model(model, "model")

        return model