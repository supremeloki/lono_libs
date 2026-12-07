"""The algorithm zoo: one thousand fitted configurations.

A configuration is one estimator plus one frozen set of hyper-parameters, e.g.
``Ridge(alpha=10)``.  The zoo is split evenly: five hundred regression
configurations and five hundred classification configurations, expanded from the
notebook's estimators over a parameter grid and interleaved round-robin so no
single algorithm floods the list.

Nothing is random at build time: the same grid, in the same order, always
produces the same thousand slots.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List

PER_FAMILY = 500

# Local template name -> the name used in the 1,000-algorithm catalogue.
# Entries not listed here are implementations the catalogue does not name.
NAME_MAP = {
    "Ridge": "Ridge Regression",
    "Lasso": "Lasso",
    "ElasticNet": "Elastic Net",
    "LassoLars": "Least Angle Regression",
    "LinearRegression": "Ordinary Least Squares",
    "BayesianRidge": "Bayesian Ridge Regression",
    "Huber": "Huber Regression",
    "SGD": "Stochastic Gradient Descent",
    "k-NN": "k-Nearest Neighbors",
    "DecisionTree": "CART",
    "RandomForest": "Random Forest",
    "ExtraTrees": "Extremely Randomized Trees",
    "GradBoost": "Gradient Boosting Machine",
    "HistGB": "HistGradientBoosting",
    "AdaBoost": "AdaBoost",
    "Bagging": "Bagging",
    "SVR": "Support Vector Regression",
    "NuSVR": "Support Vector Regression",
    "KernelRidge": "Kernel Ridge Regression",
    "MLP": "Multilayer Perceptron",
    "PLS": "Partial Least Squares",
    "Tweedie": "Tweedie Regression",
    "Poisson": "Poisson Regression",
    "Gamma": "Gamma Regression",
    "Quantile": "Quantile Regression",
    "RANSAC": "RANSAC",
    "TheilSen": "Theil-Sen Estimator",
    "PassiveAggressive": "Passive-Aggressive",
    "GaussianProcess": "Gaussian Process Regression",
    "Stacking": "Stacking",
    "Voting": "Soft Voting",
    "Logistic": "Logistic Regression",
    "SVC": "Support Vector Machine",
    "NuSVC": "Nu-SVM",
    "LinearSVC": "Support Vector Machine",
    "NaiveBayes": "Gaussian Naive Bayes",
    "BernoulliNB": "Bernoulli Naive Bayes",
    "LDA": "Linear Discriminant Analysis",
    "QDA": "Quadratic Discriminant Analysis",
    "Perceptron": "Perceptron",
    "NearestCentroid": "Nearest Centroid",
    "SGDClf": "Stochastic Gradient Descent",
    "Dummy": "ZeroR",
}


def _regression_templates() -> List[Dict[str, Any]]:
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import (
        AdaBoostRegressor,
        BaggingRegressor,
        ExtraTreesRegressor,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
        StackingRegressor,
        VotingRegressor,
    )
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import (
        BayesianRidge,
        ElasticNet,
        GammaRegressor,
        HuberRegressor,
        Lasso,
        LassoLars,
        LinearRegression,
        PassiveAggressiveRegressor,
        PoissonRegressor,
        QuantileRegressor,
        RANSACRegressor,
        Ridge,
        SGDRegressor,
        TheilSenRegressor,
        TweedieRegressor,
    )
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR, LinearSVR, NuSVR
    from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

    return [
        {
            "name": "Ridge",
            "make": lambda alpha=1.0: Ridge(alpha=alpha),
            "grid": {
                "alpha": [
                    0.001,
                    0.003,
                    0.01,
                    0.03,
                    0.1,
                    0.3,
                    1.0,
                    3.0,
                    10.0,
                    30.0,
                    100.0,
                    300.0,
                    1000.0,
                    3000.0,
                ]
            },
        },
        {
            "name": "Lasso",
            "make": lambda alpha=0.001: Lasso(alpha=alpha, max_iter=5000),
            "grid": {
                "alpha": [
                    1e-04,
                    0.0003,
                    0.001,
                    0.003,
                    0.01,
                    0.03,
                    0.1,
                    0.3,
                    1.0,
                    3.0,
                    10.0,
                    30.0,
                    100.0,
                ]
            },
        },
        {
            "name": "ElasticNet",
            "make": lambda alpha=0.001, l1_ratio=0.5: ElasticNet(
                alpha=alpha, l1_ratio=l1_ratio, max_iter=5000
            ),
            "grid": {
                "alpha": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],
                "l1_ratio": [0.1, 0.3, 0.6, 0.9],
            },
        },
        {
            "name": "LassoLars",
            "make": lambda alpha=0.001: LassoLars(alpha=alpha),
            "grid": {"alpha": [1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]},
        },
        {"name": "LinearRegression", "make": lambda: LinearRegression(), "grid": {}},
        {
            "name": "BayesianRidge",
            "make": lambda alpha_1=1e-6: BayesianRidge(alpha_1=alpha_1),
            "grid": {"alpha_1": [1e-10, 1e-9, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-1]},
        },
        {
            "name": "Huber",
            "make": lambda epsilon=1.35, alpha=0.0001: HuberRegressor(
                epsilon=epsilon, alpha=alpha, max_iter=500
            ),
            "grid": {"epsilon": [1.05, 1.1, 1.35, 2.0], "alpha": [1e-06, 1e-05, 1e-04, 1e-02]},
        },
        {
            "name": "SGD",
            "make": lambda alpha=0.0001, eta0=0.01, penalty="l2": SGDRegressor(
                alpha=alpha, eta0=eta0, penalty=penalty, max_iter=2000, random_state=0
            ),
            "grid": {
                "alpha": [1e-05, 1e-04, 1e-03, 1e-02],
                "eta0": [0.001, 0.01, 0.1],
                "penalty": ["l2", "l1"],
            },
        },
        {
            "name": "k-NN",
            "make": lambda n_neighbors=5, weights="uniform", p=2: KNeighborsRegressor(
                n_neighbors=n_neighbors, weights=weights, p=p
            ),
            "grid": {
                "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51],
                "weights": ["uniform", "distance"],
                "p": [1, 2],
            },
        },
        {
            "name": "DecisionTree",
            "make": lambda max_depth=None, min_samples_leaf=1, criterion="squared_error": (
                DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    criterion=criterion,
                    random_state=0,
                )
            ),
            "grid": {
                "max_depth": [3, 5, 8, 12, 20, None],
                "min_samples_leaf": [1, 3, 10],
                "criterion": ["squared_error", "friedman_mse", "absolute_error"],
            },
        },
        {
            "name": "ExtraTree",
            "make": lambda max_depth=None, min_samples_leaf=1: ExtraTreeRegressor(
                max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=0
            ),
            "grid": {"max_depth": [3, 5, 8, 12, 20, None], "min_samples_leaf": [1, 5]},
        },
        {
            "name": "RandomForest",
            "make": lambda n_estimators=100, max_depth=None, max_features=1.0, min_samples_leaf=1: (
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_features=max_features,
                    min_samples_leaf=min_samples_leaf,
                    random_state=0,
                    n_jobs=1,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200, 300],
                "max_depth": [None, 10],
                "max_features": [0.5, 1.0],
                "min_samples_leaf": [1, 5],
            },
        },
        {
            "name": "ExtraTrees",
            "make": lambda n_estimators=100, max_depth=None, min_samples_leaf=1: (
                ExtraTreesRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=0,
                    n_jobs=1,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [1, 5],
            },
        },
        {
            "name": "GradBoost",
            "make": lambda n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0: (
                GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=subsample,
                    random_state=0,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.05, 0.1, 0.3],
                "max_depth": [2, 3, 5],
                "subsample": [0.8, 1.0],
            },
        },
        {
            "name": "HistGB",
            "make": lambda learning_rate=0.1, max_depth=None, max_iter=100: (
                HistGradientBoostingRegressor(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    max_iter=max_iter,
                    random_state=0,
                )
            ),
            "grid": {
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [None, 4, 8],
                "max_iter": [100, 300],
            },
        },
        {
            "name": "AdaBoost",
            "make": lambda n_estimators=50, learning_rate=1.0, loss="linear": AdaBoostRegressor(
                n_estimators=n_estimators, learning_rate=learning_rate, loss=loss, random_state=0
            ),
            "grid": {
                "n_estimators": [25, 50, 100],
                "learning_rate": [0.5, 1.0, 2.0],
                "loss": ["linear", "square"],
            },
        },
        {
            "name": "Bagging",
            "make": lambda n_estimators=20, max_samples=1.0, bootstrap_features=False: (
                BaggingRegressor(
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    bootstrap_features=bootstrap_features,
                    random_state=0,
                    n_jobs=1,
                )
            ),
            "grid": {
                "n_estimators": [10, 20, 50],
                "max_samples": [0.5, 0.8, 1.0],
                "bootstrap_features": [False, True],
            },
        },
        {
            "name": "SVR",
            "make": lambda C=1.0, gamma="scale", kernel="rbf": SVR(C=C, gamma=gamma, kernel=kernel),
            "grid": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", 0.05, 0.2],
                "kernel": ["rbf", "linear"],
            },
        },
        {
            "name": "NuSVR",
            "make": lambda C=1.0, nu=0.5: NuSVR(C=C, nu=nu),
            "grid": {"C": [0.3, 1.0, 10.0, 100.0], "nu": [0.2, 0.5, 0.8]},
        },
        {
            "name": "LinearSVR",
            "make": lambda C=1.0, loss="epsilon_insensitive": LinearSVR(
                C=C, loss=loss, max_iter=5000, random_state=0
            ),
            "grid": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "loss": ["epsilon_insensitive", "squared_epsilon_insensitive"],
            },
        },
        {
            "name": "KernelRidge",
            "make": lambda alpha=1.0, kernel="rbf", gamma=None: KernelRidge(
                alpha=alpha, kernel=kernel, gamma=gamma
            ),
            "grid": {
                "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
                "kernel": ["rbf", "linear"],
                "gamma": [None, 0.1],
            },
        },
        {
            "name": "MLP",
            "make": lambda hidden_layer_sizes=(100,), alpha=0.0001, solver="adam": MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                solver=solver,
                max_iter=800,
                random_state=0,
            ),
            "grid": {
                "hidden_layer_sizes": [(50,), (100,), (100, 50)],
                "alpha": [1e-04, 1e-02],
                "solver": ["adam", "lbfgs"],
            },
        },
        {
            "name": "PLS",
            "make": lambda n_components=2: PLSRegression(n_components=n_components),
            "grid": {"n_components": [1, 2, 3, 4, 5]},
        },
        {
            "name": "Tweedie",
            "make": lambda power=1.5, alpha=1e-3: TweedieRegressor(
                power=power, alpha=alpha, max_iter=1000
            ),
            "grid": {"power": [1.0, 1.5, 2.0], "alpha": [1e-04, 1e-02, 1.0]},
        },
        {
            "name": "Poisson",
            "make": lambda alpha=1e-3: PoissonRegressor(alpha=alpha, max_iter=1000),
            "grid": {"alpha": [1e-04, 1e-02, 1.0, 10.0]},
        },
        {
            "name": "Gamma",
            "make": lambda alpha=1e-3: GammaRegressor(alpha=alpha, max_iter=1000),
            "grid": {"alpha": [1e-04, 1e-02, 1.0, 10.0]},
        },
        {
            "name": "Quantile",
            "make": lambda quantile=0.5, alpha=1e-3: QuantileRegressor(
                quantile=quantile, alpha=alpha, solver="highs"
            ),
            "grid": {"quantile": [0.1, 0.25, 0.5, 0.75, 0.9], "alpha": [1e-06, 1e-03]},
        },
        {
            "name": "RANSAC",
            "make": lambda min_samples=None: RANSACRegressor(
                min_samples=min_samples, random_state=0
            ),
            "grid": {"min_samples": [None, 0.3, 0.5, 0.8]},
        },
        {
            "name": "TheilSen",
            "make": lambda max_subpopulation=200: TheilSenRegressor(
                max_subpopulation=max_subpopulation, random_state=0, n_jobs=1
            ),
            "grid": {"max_subpopulation": [200, 500, 1000]},
        },
        {
            "name": "PassiveAggressive",
            "make": lambda C=1.0, loss="epsilon_insensitive": PassiveAggressiveRegressor(
                C=C, loss=loss, max_iter=2000, random_state=0
            ),
            "grid": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "loss": ["epsilon_insensitive", "squared_epsilon_insensitive"],
            },
        },
        {
            "name": "Dummy",
            "make": lambda strategy="mean": DummyRegressor(
                strategy=strategy, quantile=0.5 if strategy == "quantile" else None
            ),
            "grid": {"strategy": ["mean", "median", "quantile"]},
        },
        {
            "name": "GaussianProcess",
            "make": lambda alpha=1e-6: GaussianProcessRegressor(alpha=alpha, random_state=0),
            "grid": {"alpha": [1e-10, 1e-08, 1e-06, 1e-03, 1e-01]},
        },
        {
            "name": "Stacking",
            "make": lambda: StackingRegressor(
                estimators=[
                    ("ridge", Ridge()),
                    ("tree", DecisionTreeRegressor(max_depth=6, random_state=0)),
                ],
                final_estimator=Ridge(),
                n_jobs=1,
            ),
            "grid": {},
        },
        {
            "name": "Voting",
            "make": lambda: VotingRegressor(
                estimators=[
                    ("ridge", Ridge()),
                    ("tree", DecisionTreeRegressor(max_depth=6, random_state=0)),
                    ("knn", KNeighborsRegressor()),
                ],
                n_jobs=1,
            ),
            "grid": {},
        },
    ]


def _classification_templates() -> List[Dict[str, Any]]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.discriminant_analysis import (
        LinearDiscriminantAnalysis,
        QuadraticDiscriminantAnalysis,
    )
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import (
        AdaBoostClassifier,
        BaggingClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
        StackingClassifier,
        VotingClassifier,
    )
    from sklearn.linear_model import (
        LogisticRegression,
        PassiveAggressiveClassifier,
        Perceptron,
        RidgeClassifier,
        SGDClassifier,
    )
    from sklearn.naive_bayes import BernoulliNB, GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, LinearSVC, NuSVC
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

    return [
        {
            "name": "Logistic",
            "make": lambda C=1.0, penalty="l2", class_weight=None: LogisticRegression(
                C=C,
                penalty=penalty,
                class_weight=class_weight,
                max_iter=2000,
                solver="lbfgs" if penalty == "l2" else "saga",
            ),
            "grid": {
                "C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                "penalty": ["l2", "l1"],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "RandomForest",
            "make": lambda n_estimators=100, max_depth=None, max_features="sqrt", min_samples_leaf=1, class_weight=None: (
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_features=max_features,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    random_state=0,
                    n_jobs=1,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 8, 16],
                "max_features": ["sqrt", 0.5],
                "min_samples_leaf": [1, 5],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "ExtraTrees",
            "make": lambda n_estimators=100, max_depth=None, class_weight=None: (
                ExtraTreesClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight=class_weight,
                    random_state=0,
                    n_jobs=1,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 8, 16],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "GradBoost",
            "make": lambda n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0: (
                GradientBoostingClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=subsample,
                    random_state=0,
                )
            ),
            "grid": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.05, 0.1, 0.3],
                "max_depth": [2, 3, 5],
                "subsample": [0.8, 1.0],
            },
        },
        {
            "name": "HistGB",
            "make": lambda learning_rate=0.1, max_depth=None, max_iter=100: (
                HistGradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    max_iter=max_iter,
                    random_state=0,
                )
            ),
            "grid": {
                "learning_rate": [0.05, 0.1, 0.2],
                "max_depth": [None, 4, 8],
                "max_iter": [100, 300],
            },
        },
        {
            "name": "AdaBoost",
            "make": lambda n_estimators=50, learning_rate=1.0: AdaBoostClassifier(
                n_estimators=n_estimators, learning_rate=learning_rate, random_state=0
            ),
            "grid": {"n_estimators": [25, 50, 75, 100], "learning_rate": [0.3, 0.5, 1.0, 2.0]},
        },
        {
            "name": "Bagging",
            "make": lambda n_estimators=20, max_samples=1.0: BaggingClassifier(
                n_estimators=n_estimators, max_samples=max_samples, random_state=0, n_jobs=1
            ),
            "grid": {"n_estimators": [10, 20, 50], "max_samples": [0.5, 0.8, 1.0]},
        },
        {
            "name": "SVC",
            "make": lambda C=1.0, gamma="scale", kernel="rbf", class_weight=None: SVC(
                C=C,
                gamma=gamma,
                kernel=kernel,
                class_weight=class_weight,
                probability=True,
                random_state=0,
            ),
            "grid": {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", 0.05, 0.2],
                "kernel": ["rbf", "linear"],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "NuSVC",
            "make": lambda nu=0.5, gamma="scale": NuSVC(
                nu=nu, gamma=gamma, probability=True, random_state=0
            ),
            "grid": {"nu": [0.2, 0.3, 0.5, 0.8], "gamma": ["scale", 0.1]},
        },
        {
            "name": "LinearSVC",
            "make": lambda C=1.0, class_weight=None: CalibratedClassifierCV(
                LinearSVC(C=C, class_weight=class_weight, max_iter=5000), cv=3
            ),
            "grid": {"C": [0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
        },
        {
            "name": "k-NN",
            "make": lambda n_neighbors=5, weights="uniform", p=2: KNeighborsClassifier(
                n_neighbors=n_neighbors, weights=weights, p=p
            ),
            "grid": {
                "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51],
                "weights": ["uniform", "distance"],
                "p": [1, 2],
            },
        },
        {
            "name": "DecisionTree",
            "make": lambda max_depth=None, min_samples_leaf=1, criterion="gini", class_weight=None: (
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    criterion=criterion,
                    class_weight=class_weight,
                    random_state=0,
                )
            ),
            "grid": {
                "max_depth": [3, 5, 8, 12, 20, None],
                "min_samples_leaf": [1, 3, 6, 10],
                "criterion": ["gini", "entropy"],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "ExtraTree",
            "make": lambda max_depth=None, min_samples_leaf=1: ExtraTreeClassifier(
                max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=0
            ),
            "grid": {"max_depth": [3, 5, 8, 12, 20, None], "min_samples_leaf": [1, 5]},
        },
        {
            "name": "NaiveBayes",
            "make": lambda var_smoothing=1e-9: GaussianNB(var_smoothing=var_smoothing),
            "grid": {"var_smoothing": [1e-12, 1e-09, 1e-06, 1e-03]},
        },
        {
            "name": "BernoulliNB",
            "make": lambda alpha=1.0: BernoulliNB(alpha=alpha),
            "grid": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        },
        {
            "name": "LDA",
            "make": lambda solver="lsqr", shrinkage="auto": LinearDiscriminantAnalysis(
                solver=solver, shrinkage=shrinkage
            ),
            "grid": {"solver": ["lsqr", "eigen"], "shrinkage": ["auto", 0.1, 0.5, 0.9]},
        },
        {
            "name": "QDA",
            "make": lambda reg_param=0.0: QuadraticDiscriminantAnalysis(reg_param=reg_param),
            "grid": {"reg_param": [0.0, 0.1, 0.3, 0.5, 0.9]},
        },
        {
            "name": "MLP",
            "make": lambda hidden_layer_sizes=(100,), alpha=0.0001, solver="adam": MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                solver=solver,
                max_iter=800,
                random_state=0,
            ),
            "grid": {
                "hidden_layer_sizes": [(50,), (100,), (100, 50)],
                "alpha": [1e-04, 1e-02],
                "solver": ["adam", "lbfgs"],
            },
        },
        {
            "name": "SGD",
            "make": lambda alpha=0.0001, loss="log_loss": SGDClassifier(
                alpha=alpha, loss=loss, max_iter=2000, random_state=0
            ),
            "grid": {
                "alpha": [1e-05, 1e-04, 1e-03, 1e-02],
                "loss": ["log_loss", "hinge", "modified_huber"],
            },
        },
        {
            "name": "RidgeClassifier",
            "make": lambda alpha=1.0: RidgeClassifier(alpha=alpha),
            "grid": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        },
        {
            "name": "Perceptron",
            "make": lambda alpha=0.0001: Perceptron(alpha=alpha, max_iter=2000, random_state=0),
            "grid": {"alpha": [1e-06, 1e-05, 1e-04, 1e-03, 1e-02]},
        },
        {
            "name": "PassiveAggressive",
            "make": lambda C=1.0: PassiveAggressiveClassifier(C=C, max_iter=2000, random_state=0),
            "grid": {"C": [0.01, 0.1, 1.0, 10.0]},
        },
        {
            "name": "NearestCentroid",
            "make": lambda shrink_threshold=None: NearestCentroid(
                shrink_threshold=shrink_threshold
            ),
            "grid": {"shrink_threshold": [None, 0.1, 0.5]},
        },
        {
            "name": "Dummy",
            "make": lambda strategy="stratified": DummyClassifier(
                strategy=strategy, random_state=0
            ),
            "grid": {"strategy": ["stratified", "most_frequent", "prior", "uniform"]},
        },
        {
            "name": "Stacking",
            "make": lambda: StackingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=1000)),
                    ("tree", DecisionTreeClassifier(max_depth=6, random_state=0)),
                ],
                final_estimator=LogisticRegression(max_iter=1000),
                n_jobs=1,
            ),
            "grid": {},
        },
        {
            "name": "Voting",
            "make": lambda voting="soft": VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=1000)),
                    ("tree", DecisionTreeClassifier(max_depth=6, random_state=0)),
                    ("knn", KNeighborsClassifier()),
                ],
                voting=voting,
                n_jobs=1,
            ),
            "grid": {"voting": ["soft", "hard"]},
        },
    ]


def _expand(templates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every template's parameter grid, interleaved so each algorithm appears early."""
    per_template: List[List[Dict[str, Any]]] = []
    for template in templates:
        keys = list(template["grid"].keys())
        values = [template["grid"][key] for key in keys]
        combos = [dict(zip(keys, combo)) for combo in itertools.product(*values)] if keys else [{}]
        rows = []
        for params in combos:
            label = template["name"] + (
                "(" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")" if params else ""
            )
            rows.append(
                {
                    "algorithm": template["name"],
                    "catalog": template.get("catalog")
                    or NAME_MAP.get(template["name"], template["name"]),
                    "label": label,
                    "params": {
                        k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                        for k, v in params.items()
                    },
                    "make": template["make"],
                    "kwargs": params,
                }
            )
        per_template.append(rows)

    out: List[Dict[str, Any]] = []
    index = 0
    while True:
        added = False
        for rows in per_template:
            if index < len(rows):
                out.append(rows[index])
                added = True
        if not added:
            break
        index += 1
    return out


def build_zoo() -> List[Dict[str, Any]]:
    """Return exactly PER_FAMILY * 2 configurations, each with a stable slot id.

    The templates are the notebook's estimators plus every catalogue entry that
    maps to a real implementation here (``impl.py``).  Two estimators share no
    catalogue name by accident: names come from ``NAME_MAP`` or the template.
    """
    import impl

    families = (
        ("regression", _regression_templates() + impl.regression_templates()),
        ("classification", _classification_templates() + impl.classification_templates()),
    )
    zoo: List[Dict[str, Any]] = []
    for family, templates in families:
        expanded = _expand(templates)
        if len(expanded) < PER_FAMILY:
            raise RuntimeError(f"{family}: only {len(expanded)} configurations, need {PER_FAMILY}")
        for offset, entry in enumerate(expanded[:PER_FAMILY]):
            zoo.append(
                {**entry, "family": family, "slot": len(zoo), "id": f"{family[:3]}-{offset:03d}"}
            )
    return zoo


def catalog_names() -> Dict[str, List[str]]:
    """Catalogue names present in the zoo, split by family."""
    out: Dict[str, List[str]] = {"regression": [], "classification": []}
    for entry in build_zoo():
        name = entry.get("catalog") or entry["algorithm"]
        if name not in out[entry["family"]]:
            out[entry["family"]].append(name)
    return out


if __name__ == "__main__":
    rows = build_zoo()
    print(
        len(rows),
        sum(1 for r in rows if r["family"] == "regression"),
        sum(1 for r in rows if r["family"] == "classification"),
    )
    for row in rows[:3]:
        print(row["slot"], row["id"], row["label"])
