import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def shift(values, periods):
    """Move the rows down by `periods`; the first rows become missing."""
    out = np.full(values.shape, np.nan)
    out[periods:] = values[: len(values) - periods]
    return out


def make_lag_features(X, y, lags: int):
    """Transform input data X, y into autoregressive form by creating `lags` columns.

    This function is called automatically during the training process
    to convert time series data into a format suitable for sklearn-based
    models. Users do NOT need to manually call this function
    or create lagged features themselves.

    Parameters
    ----------
    X : array of shape (n, d)
        Input features, which may contain temporal features and/or exogenous variables.

    y : array_like, (1d)
        Target vector (time series values to forecast).

    lags : int
        Number of lagged time steps to use as features.

    Returns
    -------
    array
        Shifted array with `lags` columns for each original feature.
        The target variable y is also lagged to prevent data leakage
        (i.e., we use y(t-1), y(t-2), ..., y(t-lags) to predict y(t)).
    """
    lag_features = []

    # make sure we show y's _previous_ value to exclude data leaks
    X = np.column_stack([X, shift(y, 1)])

    X_lag = X.copy()
    for i in range(0, lags):
        lag_features.append(X_lag)
        X_lag = shift(X_lag, 1)

    X_lags = np.concatenate(lag_features, axis=1)
    X_out = X_lags[~np.isnan(X_lags).any(axis=1)]
    assert len(X_out) + lags == len(X)
    return X_out


class SklearnWrapper:
    """Wrapper class for using sklearn-based models for time series forecasting.

    This wrapper automatically handles the transformation of time series data into
    a supervised learning format by creating lagged features. It trains separate
    models for each step in the forecast horizon.
    """

    def __init__(
        self,
        model_class: type,
        horizon: int,
        lags: int,
        init_params: dict = None,
        fit_params: dict = None,
        pca_features: bool = False,
    ):
        init_params = init_params if init_params else {}
        self.fit_params = fit_params if fit_params else {}
        self.lags = lags
        self.horizon = horizon
        # TODO: use multiregression where available
        self.models = [model_class(**init_params) for _ in range(horizon)]
        self.pca_features = pca_features
        if self.pca_features:
            self.norm = StandardScaler()
            self.pca = None

    def fit(self, X, y, **kwargs):
        self._X = X
        self._y = y

        fit_params = {**self.fit_params, **kwargs}
        X_feat = make_lag_features(X, y, self.lags)
        if self.pca_features:
            X_trans = self.norm.fit_transform(X_feat)

            cum_expl_var = np.cumsum(PCA(svd_solver="full").fit(X_trans).explained_variance_ratio_)
            self.pca = PCA(svd_solver="full", n_components=np.argmax(1 - cum_expl_var < 1e-6))
            X_trans = self.pca.fit_transform(X_trans)
        else:
            X_trans = X_feat

        for i, model in enumerate(self.models):
            offset = i + self.lags
            if len(X) > offset:
                model.fit(X_trans[: len(X) - offset], y[offset:], **fit_params)
            else:
                print("[INFO]: Length of data should longer than period + lags.")
        return self

    def predict(self, X, X_train=None, y_train=None):
        if X_train is None:
            X_train = self._X
        if y_train is None:
            y_train = self._y

        Xall = np.concatenate([X_train, X], axis=0)
        y = np.concatenate([y_train, np.full(len(X), np.nan)])

        X_feat = make_lag_features(Xall[: len(X_train) + 1], y[: len(X_train) + 1], self.lags)
        if self.pca_features:
            X_trans = self.pca.transform(self.norm.transform(X_feat))
        else:
            X_trans = X_feat
        # predict all horizons from the latest features vector
        preds = np.array([m.predict(X_trans[-1:])[0] for m in self.models])
        if len(preds) < len(X):
            # recursive call if len(X) > trained horizon
            y_train = np.concatenate([y_train, preds])
            preds = np.concatenate(
                [
                    preds,
                    self.predict(
                        X=Xall[len(y_train) :],
                        X_train=Xall[: len(y_train)],
                        y_train=y_train,
                    ),
                ]
            )
        if len(preds) > len(X):
            preds = preds[: len(X)]

        return preds
