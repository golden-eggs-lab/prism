"""Train-on-Synthetic, Test-on-Real evaluation (Section 7.1 of the paper)."""
import argparse
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import metrics
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from metadata import _get_original_data, _get_targets

warnings.simplefilter("ignore")

RANDOM_STATE = 0
METRICS = ["F1", "Accuracy", "Recall", "Precision", "AUROC", "AUPRC"]


def _classifiers():
    return [
        LogisticRegression(random_state=RANDOM_STATE),
        AdaBoostClassifier(random_state=RANDOM_STATE),
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        xgb.XGBClassifier(random_state=RANDOM_STATE),
        RandomForestClassifier(random_state=RANDOM_STATE),
        BernoulliNB(),
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        BaggingClassifier(random_state=RANDOM_STATE),
        MLPClassifier(random_state=RANDOM_STATE),
    ]


def _load(path_true, path_syn):
    df_true = pd.read_csv(path_true).dropna()
    df_syn = pd.read_csv(path_syn).dropna()
    assert set(df_true.columns) == set(df_syn.columns)
    for attr in df_true.columns:
        df_syn[attr] = df_syn[attr].astype(df_true[attr].dtype)
    num_attrs = df_true.select_dtypes(include=np.number).columns.tolist()
    for df in (df_true, df_syn):
        for attr in df_true.columns:
            if attr not in num_attrs:
                df[attr] = df[attr].astype(str).str.lower()
    return df_true, df_syn, num_attrs


def _score(clf, X_train, y_train, X_test, y_test):
    if y_train.nunique() < 2:
        y_pred = y_proba = [y_train.iloc[0]] * len(X_test)
    else:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
    try:
        auroc = metrics.roc_auc_score(y_test, y_proba)
    except ValueError:
        auroc = 0
    return [
        metrics.f1_score(y_test, y_pred),
        metrics.accuracy_score(y_test, y_pred),
        metrics.recall_score(y_test, y_pred),
        metrics.precision_score(y_test, y_pred),
        auroc,
        metrics.average_precision_score(y_test, y_proba),
    ]


def evaluate(dataset_name, path_syn, sample_size, test_size):
    path_true = _get_original_data(dataset_name)
    on_true = os.path.abspath(path_syn) == os.path.abspath(path_true)
    df_true, df_syn, num_attrs = _load(path_true, path_syn)
    df_true = df_true.sample(n=sample_size, random_state=RANDOM_STATE)
    df_syn = df_syn.sample(n=min(sample_size, len(df_syn)), random_state=RANDOM_STATE)

    scores = []
    for target, pos in zip(*_get_targets(dataset_name)):
        df = pd.concat([df_true, df_syn], ignore_index=True)
        features = [attr for attr in num_attrs if attr != target]
        if features:
            df[features] = MinMaxScaler().fit_transform(df[features])
        if target in num_attrs:
            df[target] = df[target].between(pos[0], pos[1]).astype(int)
        else:
            df[target] = df[target].isin(pos).astype(int)
        df = pd.get_dummies(df)
        df.columns = [re.sub(r"[\[\]<]", "_", str(col)) for col in df.columns]

        X, y = df.drop(columns=target), df[target]
        n_true = len(df_true)
        _, X_true_test, _, y_true_test = train_test_split(
            X.iloc[:n_true], y.iloc[:n_true], test_size=test_size, random_state=RANDOM_STATE)
        X_syn_train, X_syn_test, y_syn_train, y_syn_test = train_test_split(
            X.iloc[n_true:], y.iloc[n_true:], test_size=test_size, random_state=RANDOM_STATE)
        X_test, y_test = (X_syn_test, y_syn_test) if on_true else (X_true_test, y_true_test)

        with ThreadPoolExecutor() as pool:
            per_clf = list(pool.map(lambda clf: _score(clf, X_syn_train, y_syn_train, X_test, y_test), _classifiers()))
        scores.append(np.mean(per_clf, axis=0))
    return dict(zip(METRICS, np.mean(scores, axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--syn", type=str, nargs="+", required=True,
                        help="name:path pairs of synthetic tables, e.g. prism:exp/adult/.../adult_syn.csv")
    parser.add_argument("--sample_size", type=int, default=2000)
    parser.add_argument("--test_size", type=float, default=0.1)
    args = parser.parse_args()

    results = {}
    for pair in args.syn:
        name, path = pair.split(":", 1)
        results[name] = evaluate(args.dataset_name, path, args.sample_size, args.test_size)
    print(pd.DataFrame.from_dict(results, orient="index").to_string(float_format="{:.4f}".format))
