"""XGBoost (CPU, hist). Same features/plumbing as lgbm.GBMBase."""
import xgboost as xgb
from .lgbm import GBMBase, SEED

PARAMS = dict(n_estimators=600, learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=5.0, tree_method="hist", enable_categorical=True,
              max_cat_to_onehot=1, n_jobs=2, random_state=SEED, verbosity=0)


class XGBModel(GBMBase):
    def _fit_model(self, X, y, w):
        self.m = xgb.XGBRegressor(**PARAMS)
        self.m.fit(X, y, sample_weight=w)

    def _predict_model(self, X):
        return self.m.predict(X)
