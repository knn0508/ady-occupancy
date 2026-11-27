"""CatBoost (CPU). Same features/plumbing as lgbm.GBMBase."""
from catboost import CatBoostRegressor
from .lgbm import GBMBase, SEED

PARAMS = dict(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=5.0, random_seed=SEED,
              thread_count=2, verbose=0, allow_writing_files=False)


class CatModel(GBMBase):
    def _prep(self, X):
        X = X.copy()
        for c in self.cats:
            X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        return X

    def _fit_model(self, X, y, w):
        self.m = CatBoostRegressor(**PARAMS)
        self.m.fit(self._prep(X), y, sample_weight=w, cat_features=self.cats)

    def _predict_model(self, X):
        return self.m.predict(self._prep(X))
