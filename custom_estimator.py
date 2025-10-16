from sklearn.base import BaseEstimator, TransformerMixin

class PreprocEstimator(BaseEstimator, TransformerMixin):
    """
    A wrapper to combine a scikit-learn preprocessor and a classifier.
    This allows the entire pipeline to be used as a single estimator,
    which is required by some fairlearn algorithms.
    """
    def __init__(self, preproc, clf):
        self.preproc = preproc
        self.clf = clf

    def fit(self, X, y, sample_weight=None):
        # Fit the preprocessor and transform the data
        Xt = self.preproc.fit_transform(X, y)
        # Fit the classifier on the transformed data
        self.clf.fit(Xt, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        # Transform the data using the fitted preprocessor
        Xt = self.preproc.transform(X)
        # Predict using the fitted classifier
        return self.clf.predict(Xt)

    def predict_proba(self, X):
        # Transform the data using the fitted preprocessor
        Xt = self.preproc.transform(X)
        # Predict probabilities using the fitted classifier
        return self.clf.predict_proba(Xt)

