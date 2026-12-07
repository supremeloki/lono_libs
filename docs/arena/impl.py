"""Catalogue entries that map to a real, fit-able implementation here.

One template per catalogue name.  A template is the same shape ``zoo.py``
already uses: a ``make`` factory and a small parameter ``grid``.  Names are
exactly the names in ``catalog.json`` so the two files stay in step.
"""

from __future__ import annotations

from typing import Any, Dict, List


def _pipelines():
    """Small helper for the estimators that need a preprocessing step."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return {
        "pcr": lambda n_components=3: make_pipeline(
            StandardScaler(), PCA(n_components=n_components), LinearRegression()
        ),
        "poly": lambda alpha=1.0: make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=alpha)
        ),
    }


def regression_templates() -> List[Dict[str, Any]]:
    import extra
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import (
        ARDRegression,
        OrthogonalMatchingPursuit,
        QuantileRegressor,
        Ridge,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    pipe = _pipelines()

    return [
        {
            "name": "Orthogonal Matching Pursuit",
            "make": lambda n_nonzero_coefs=5: OrthogonalMatchingPursuit(
                n_nonzero_coefs=n_nonzero_coefs
            ),
            "grid": {"n_nonzero_coefs": [2, 4, 6, 8, 12]},
        },
        {
            "name": "Automatic Relevance Determination",
            "make": lambda alpha_1=1e-6: ARDRegression(alpha_1=alpha_1, max_iter=300),
            "grid": {"alpha_1": [1e-8, 1e-6, 1e-4, 1e-2]},
        },
        {
            "name": "Principal Component Regression",
            "make": pipe["pcr"],
            "grid": {"n_components": [2, 3, 4, 5, 6]},
        },
        {
            "name": "Polynomial Regression",
            "make": pipe["poly"],
            "grid": {"alpha": [0.01, 0.1, 1.0, 10.0]},
        },
        {
            "name": "Quantile Regression",
            "make": lambda alpha=0.5: GradientBoostingRegressor(
                loss="quantile", alpha=alpha, n_estimators=50, random_state=0
            ),
            "grid": {"alpha": [0.25, 0.5, 0.75]},
        },
        {"name": "Total Least Squares", "make": lambda: extra.TotalLeastSquares(), "grid": {}},
        {
            "name": "Deming Regression",
            "make": lambda lambda_=1.0: extra.DemingRegression(lambda_=lambda_),
            "grid": {"lambda_": [0.5, 1.0, 2.0]},
        },
        {
            "name": "Least Absolute Deviations",
            "make": lambda alpha=1e-4: QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs"),
            "grid": {"alpha": [1e-6, 1e-4, 1e-2]},
        },
        {
            "name": "Liu Estimator",
            "make": lambda d=0.5: extra.LiuEstimator(d=d),
            "grid": {"d": [0.1, 0.3, 0.5, 0.7, 0.9]},
        },
        {
            "name": "Dantzig Selector",
            "make": lambda delta_ratio=0.1: extra.DantzigSelector(delta_ratio=delta_ratio),
            "grid": {"delta_ratio": [0.05, 0.1, 0.25]},
        },
        {
            "name": "Nadaraya-Watson Estimator",
            "make": lambda bandwidth=1.0: extra.NadarayaWatson(bandwidth=bandwidth),
            "grid": {"bandwidth": [0.5, 1.0, 2.0]},
        },
        {
            "name": "Stepwise Regression",
            "make": lambda n_features=5: extra.StepwiseRegression(n_features=n_features),
            "grid": {"n_features": [3, 5, 8, 12]},
        },
        {
            "name": "Generalized Additive Model",
            "make": lambda alpha=1.0: make_pipeline(
                SplineTransformer(n_knots=4, degree=3), Ridge(alpha=alpha)
            ),
            "grid": {"alpha": [0.1, 1.0, 10.0, 100.0]},
        },
        {
            "name": "XGBoost",
            "make": lambda n_estimators=200, max_depth=4, learning_rate=0.1: _xgb_reg(
                n_estimators, max_depth, learning_rate
            ),
            "grid": {
                "n_estimators": [200, 400],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.05, 0.1],
            },
        },
        {
            "name": "LightGBM",
            "make": lambda n_estimators=200, num_leaves=31, learning_rate=0.1: _lgbm_reg(
                n_estimators, num_leaves, learning_rate
            ),
            "grid": {
                "n_estimators": [200, 400],
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.05, 0.1],
            },
        },
    ]


def classification_templates() -> List[Dict[str, Any]]:
    import extra
    from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
    from sklearn.naive_bayes import ComplementNB, MultinomialNB
    from sklearn.neighbors import NearestCentroid, RadiusNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
    from sklearn.tree import DecisionTreeClassifier

    return [
        {
            "name": "Label Propagation",
            "make": lambda kernel="rbf": LabelPropagation(kernel=kernel, max_iter=500),
            "grid": {"kernel": ["rbf", "knn"]},
        },
        {
            "name": "Label Spreading",
            "make": lambda kernel="rbf", alpha=0.2: LabelSpreading(
                kernel=kernel, alpha=alpha, max_iter=500
            ),
            "grid": {"kernel": ["rbf", "knn"], "alpha": [0.2, 0.5]},
        },
        {
            "name": "One-vs-Rest",
            "make": lambda C=1.0: OneVsRestClassifier(_logit(C)),
            "grid": {"C": [0.1, 1.0, 10.0]},
        },
        {
            "name": "One-vs-One",
            "make": lambda C=1.0: OneVsOneClassifier(_logit(C)),
            "grid": {"C": [0.1, 1.0, 10.0]},
        },
        {
            "name": "Balanced Random Forest",
            "make": lambda n_estimators=100, max_depth=None: RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced_subsample",
                random_state=0,
                n_jobs=1,
            ),
            "grid": {"n_estimators": [100, 200], "max_depth": [None, 8, 16]},
        },
        {
            "name": "Pasting",
            "make": lambda n_estimators=20, max_samples=0.6: BaggingClassifier(
                n_estimators=n_estimators,
                max_samples=max_samples,
                bootstrap=False,
                random_state=0,
                n_jobs=1,
            ),
            "grid": {"n_estimators": [10, 20, 40], "max_samples": [0.4, 0.6, 0.8]},
        },
        {
            "name": "Random Subspace Method",
            "make": lambda n_estimators=20, max_features=0.6: BaggingClassifier(
                n_estimators=n_estimators,
                max_features=max_features,
                bootstrap=False,
                bootstrap_features=True,
                random_state=0,
                n_jobs=1,
            ),
            "grid": {"n_estimators": [10, 20, 40], "max_features": [0.4, 0.6, 0.8]},
        },
        {
            "name": "Random Patches",
            "make": lambda n_estimators=20, max_samples=0.6, max_features=0.6: BaggingClassifier(
                n_estimators=n_estimators,
                max_samples=max_samples,
                max_features=max_features,
                bootstrap=True,
                bootstrap_features=True,
                random_state=0,
                n_jobs=1,
            ),
            "grid": {
                "n_estimators": [10, 20, 40],
                "max_samples": [0.4, 0.6, 0.8],
                "max_features": [0.4, 0.6],
            },
        },
        {
            "name": "Probit Model",
            "make": lambda max_iter=40: extra.ProbitClassifier(max_iter=max_iter),
            "grid": {"max_iter": [25, 50]},
        },
        {
            "name": "Least-Squares SVM",
            "make": lambda C=1.0, gamma="scale": extra.LeastSquaresSVM(C=C, gamma=gamma),
            "grid": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.02]},
        },
        {
            "name": "Voted Perceptron",
            "make": lambda epochs=10: extra.VotedPerceptron(epochs=epochs),
            "grid": {"epochs": [5, 10, 25]},
        },
        {
            "name": "OneR",
            "make": lambda n_thresholds=12: extra.OneR(n_thresholds=n_thresholds),
            "grid": {"n_thresholds": [6, 12, 20]},
        },
        {
            "name": "Decision Stump",
            "make": lambda criterion="gini": DecisionTreeClassifier(
                max_depth=1, criterion=criterion, random_state=0
            ),
            "grid": {"criterion": ["gini", "entropy"]},
        },
        {"name": "Rocchio Classifier", "make": lambda: NearestCentroid(), "grid": {}},
        {
            "name": "Self-Training",
            "make": lambda threshold=0.75: SelfTrainingClassifier(
                LogisticRegression(max_iter=2000), threshold=threshold
            ),
            "grid": {"threshold": [0.6, 0.75, 0.9]},
        },
        {
            "name": "Error-Correcting Output Codes",
            "make": lambda code_size=1.5: OutputCodeClassifier(
                LogisticRegression(max_iter=2000), code_size=code_size, random_state=0
            ),
            "grid": {"code_size": [1.0, 1.5, 2.0]},
        },
        {
            "name": "Radius Neighbors",
            "make": lambda radius=10.0, weights="distance": RadiusNeighborsClassifier(
                radius=radius, weights=weights, outlier_label="most_frequent"
            ),
            "grid": {"radius": [5.0, 10.0, 20.0, 40.0], "weights": ["uniform", "distance"]},
        },
        {
            "name": "Multinomial Naive Bayes",
            "make": lambda alpha=1.0: make_pipeline(
                MinMaxScaler(), MultinomialNB(alpha=alpha, fit_prior=True)
            ),
            "grid": {"alpha": [0.01, 0.1, 0.5, 1.0, 5.0]},
        },
        {
            "name": "Complement Naive Bayes",
            "make": lambda alpha=1.0: make_pipeline(
                MinMaxScaler(), ComplementNB(alpha=alpha, norm=True)
            ),
            "grid": {"alpha": [0.01, 0.1, 0.5, 1.0, 5.0]},
        },
        {
            "name": "DART",
            "make": lambda n_estimators=200, rate_drop=0.1: _dart_clf(n_estimators, rate_drop),
            "grid": {"n_estimators": [200, 400], "rate_drop": [0.1, 0.3]},
        },
        {
            "name": "XGBoost",
            "make": lambda n_estimators=200, max_depth=4, learning_rate=0.1: _xgb_clf(
                n_estimators, max_depth, learning_rate
            ),
            "grid": {
                "n_estimators": [200, 400],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.05, 0.1],
            },
        },
        {
            "name": "LightGBM",
            "make": lambda n_estimators=200, num_leaves=31, learning_rate=0.1: _lgbm_clf(
                n_estimators, num_leaves, learning_rate
            ),
            "grid": {
                "n_estimators": [200, 400],
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.05, 0.1],
            },
        },
    ]


def _logit(C: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=2000)


def _xgb_reg(n_estimators, max_depth, learning_rate):
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=1,
        random_state=0,
        verbosity=0,
    )


def _xgb_clf(n_estimators, max_depth, learning_rate):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=1,
        random_state=0,
        verbosity=0,
    )


def _lgbm_reg(n_estimators, num_leaves, learning_rate):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_jobs=1,
        random_state=0,
        verbose=-1,
    )


def _lgbm_clf(n_estimators, num_leaves, learning_rate):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_jobs=1,
        random_state=0,
        verbose=-1,
    )


def _dart_clf(n_estimators, rate_drop):
    from xgboost import XGBClassifier

    return XGBClassifier(
        booster="dart",
        n_estimators=n_estimators,
        rate_drop=rate_drop,
        n_jobs=1,
        random_state=0,
        verbosity=0,
    )


# Catalogue names that have no honest implementation here, with the reason.
# A name that is not in this map falls back to its category's reason.
BLOCKED = {
    "Weighted Least Squares": "needs a weight per row; the table has no weights column",
    "Generalized Least Squares": "needs a covariance structure across rows",
    "Adaptive Lasso": "needs an initial estimator and per-coefficient weights",
    "Group Lasso": "needs a declared grouping of the features",
    "Fused Lasso": "needs an ordering of the features",
    "Least Median of Squares": "needs the robustbase / statsmodels package",
    "Least Trimmed Squares": "needs the robustbase / statsmodels package",
    "MM-Estimator": "needs the robustbase / statsmodels package",
    "S-Estimator": "needs the robustbase / statsmodels package",
    "Expectile Regression": "needs statsmodels",
    "Isotonic Regression": "needs one ordered feature; the 44 columns are standardised interactions",
    "Negative Binomial Regression": "needs statsmodels",
    "Beta Regression": "needs statsmodels",
    "Tobit Regression": "needs statsmodels",
    "Cox Proportional Hazards": "needs survival data with censoring",
    "Accelerated Failure Time": "needs survival data with censoring",
    "Generalized Linear Model": "already scored as Poisson, Gamma and Tweedie regression; a separate entry would be the same estimator",
    "MARS": "needs pyearth",
    "LOESS": "needs statsmodels",
    "Smoothing Splines": "needs a spline-penalty solver; the GAM entry uses the same B-spline basis",
    "P-Splines": "needs a difference penalty; the GAM entry uses the same B-spline basis with a ridge penalty",
    "Relevance Vector Machine": "needs the RVM package",
    "SCAD": "needs a proximal solver",
    "Minimax Concave Penalty": "needs a proximal solver",
    "SLOPE": "needs the celer / slope package",
    "BART": "needs the bartpy package",
    "Projection Pursuit Regression": "needs a custom projection optimiser",
    "Mixed-Effects Model": "needs statsmodels and a grouping column",
    "Generalized Estimating Equations": "needs statsmodels and a grouping column",
    "Dirichlet Regression": "needs a simplex-valued target",
    "Zero-Inflated Regression": "needs a zero-inflated target model",
    "Hurdle Model": "needs a hurdle target model",
    "M5 Model Tree": "needs an M5 rule learner",
    "Cubist": "needs the Cubist rule learner",
    "Symbolic Regression": "needs gplearn",
    "Explainable Boosting Machine": "needs the interpret package",
    "GAMLSS": "needs a distributional-regression package",
    "Horseshoe Regression": "needs a Bayesian sampler",
    "Spike-and-Slab Regression": "needs a Bayesian sampler",
    "Passing-Bablok Regression": "needs paired method-comparison data",
    "Segmented Regression": "needs known breakpoints",
    "Categorical Naive Bayes": "needs non-negative integer features; this table is standardised",
    "Tree-Augmented Naive Bayes": "needs pgmpy",
    "Averaged One-Dependence Estimators": "needs pgmpy",
    "Regularized Discriminant Analysis": "needs a discriminant-analysis package",
    "Mixture Discriminant Analysis": "needs a mixture package",
    "Flexible Discriminant Analysis": "needs the mda package",
    "ID3": "needs categorical splits; this table is numeric",
    "C4.5": "needs categorical splits and pruning",
    "C5.0": "needs categorical splits and pruning",
    "CHAID": "needs categorical splits",
    "QUEST": "needs categorical splits",
    "Conditional Inference Tree": "needs partykit",
    "Oblique Decision Tree": "needs an oblique-split learner",
    "Hoeffding Tree": "needs a streaming learner",
    "RIPPER": "needs a rule-learner package",
    "PART": "needs a rule-learner package",
    "CN2": "needs a rule-learner package",
    "Learning Vector Quantization": "needs sklearn-lvq",
    "ALMA": "needs a rule-learner package",
    "Winnow": "needs a mistake-driven learner package",
    "Pegasos": "needs the SGD hinge-loss solver; the SGD entry already covers it",
    "Co-Training": "needs two independent feature views",
    "Tri-Training": "needs three base learners on split views",
    "Binary Relevance": "needs multi-label targets",
    "Classifier Chains": "needs multi-label targets",
    "Label Powerset": "needs multi-label targets",
    "RAkEL": "needs multi-label targets",
    "ML-kNN": "needs multi-label targets",
    "TabPFN": "needs the pretrained checkpoint download",
    "TabNet": "needs pytorch-tabnet",
    "TabTransformer": "needs a pretrained transformer checkpoint",
    "FT-Transformer": "needs a pretrained transformer checkpoint",
    "SAINT": "needs a pretrained transformer checkpoint",
    "NODE": "needs a pretrained neural oblivious checkpoint",
    "TabICL": "needs a pretrained checkpoint",
    "TabDPT": "needs a pretrained checkpoint",
    "Mitra": "needs a pretrained checkpoint",
    "TabM": "needs a pretrained checkpoint",
    "RealMLP": "needs a tuned torch pipeline",
    "ROCKET": "needs a time-series pipeline",
    "MiniRocket": "needs a time-series pipeline",
    "HIVE-COTE": "needs a time-series pipeline",
    "InceptionTime": "needs a time-series pipeline",
    "Shapelet Transform": "needs a time-series pipeline",
    "BOSS Ensemble": "needs a time-series pipeline",
    "Time Series Forest": "needs a time-series pipeline",
    "Proximity Forest": "needs a time-series pipeline",
    "Rotation Forest": "needs a rotation-forest package",
    "LogitBoost": "the Gradient Boosting entry already uses logistic loss",
    "BrownBoost": "needs a boosting package",
    "LPBoost": "needs a boosting package",
    "TotalBoost": "needs a boosting package",
    "MadaBoost": "needs a boosting package",
    "RUSBoost": "needs imbalanced-learn",
    "SMOTEBoost": "needs imbalanced-learn",
    "Stochastic Gradient Boosting": "the Gradient Boosting entry already draws subsamples",
    "CatBoost": "the catboost wheel does not build for this Python",
    "NGBoost": "needs the ngboost package",
    "Blending": "needs a hold-out stacking split; Stacking already runs cross-validated",
    "Super Learner": "Stacking with cross-validation is this estimator, already scored",
    "Bayesian Model Averaging": "needs a Bayesian sampler",
    "Cascade Generalization": "needs staged model chaining",
    "Deep Forest": "needs the deep-forest package",
    "Mixture of Experts": "needs a gating network and a torch pipeline",
    "Snapshot Ensembles": "needs a cyclic-learning-rate torch pipeline",
    "Fast Geometric Ensembling": "needs a torch pipeline",
    "Stochastic Weight Averaging": "needs a torch pipeline",
    "Deep Ensembles": "needs a torch pipeline",
    "MultiBoosting": "needs a boosting package",
    "Wagging": "needs a weighted-bootstrap package",
    "GentleBoost": "the AdaBoost entry already covers exponential-loss boosting",
    "EasyEnsemble": "needs imbalanced-learn",
    "Quantile Regression Forest": "needs quantile-forest",
    "Causal Forest": "needs econml and treatment data",
    "Random Survival Forest": "needs survival data with censoring",
    "Mondrian Forest": "needs a streaming learner",
    "Adaptive Random Forest": "needs a streaming learner",
    "Oblique Random Forest": "needs an oblique-split learner",
    "RuleFit": "needs the rulefit package",
    "Caruana Ensemble Selection": "needs an inner cross-validated model pool",
    "Gaussian Process Regression": "O(n^3) fit; too slow for 1,000 configurations here",
    "Gaussian Process Classification": "O(n^3) fit; too slow for 1,000 configurations here",
}
