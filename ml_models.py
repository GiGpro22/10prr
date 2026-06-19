# обучение 5 моделей + gridsearch, сохранение метрик и roc
import json
import warnings

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier

import config
import database

warnings.filterwarnings("ignore")


def calc_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def get_models():
    # 5 моделей, у каждой >= 3 параметра в gridsearch
    specs = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000),
            {"C": [0.1, 1.0, 10.0], "penalty": ["l2"], "solver": ["lbfgs", "liblinear"]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=config.RANDOM_STATE),
            {"n_estimators": [100, 200], "max_depth": [None, 20], "min_samples_split": [2, 5]},
        ),
        "MLPClassifier": (
            MLPClassifier(max_iter=300, random_state=config.RANDOM_STATE),
            {"hidden_layer_sizes": [(64,), (128,)], "alpha": [1e-4, 1e-3],
             "activation": ["relu", "tanh"]},
        ),
    }

    try:
        from xgboost import XGBClassifier
        specs["XGBoost"] = (
            XGBClassifier(eval_metric="logloss", use_label_encoder=False,
                          random_state=config.RANDOM_STATE),
            {"n_estimators": [100, 200], "max_depth": [3, 6], "learning_rate": [0.1, 0.3]},
        )
    except ImportError:
        print("xgboost не стоит, пропускаю")

    try:
        from catboost import CatBoostClassifier
        specs["CatBoost"] = (
            CatBoostClassifier(verbose=0, random_state=config.RANDOM_STATE),
            {"depth": [4, 6], "iterations": [200, 300], "learning_rate": [0.05, 0.1]},
        )
    except ImportError:
        print("catboost не стоит, пропускаю")

    return specs


def train_all():
    df = database.load_reviews()
    df = df[df["sentiment"].notna()].copy()
    df["sentiment"] = df["sentiment"].astype(int)
    print(f"примеров: {len(df)}, позитив: {int(df['sentiment'].sum())}, негатив: {int((df['sentiment']==0).sum())}")

    vec = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2))
    x = vec.fit_transform(df["text"].values)
    y = df["sentiment"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )

    specs = get_models()
    results = {}
    roc_data = {}
    best = (None, None, -1.0)

    for name, (est, grid) in specs.items():
        print(f"\n--- {name} ---")

        est.fit(x_train, y_train)
        m_before = calc_metrics(y_test, est.predict(x_test))
        print(f"  до тюнинга F1={m_before['f1']}")

        search = GridSearchCV(est, grid, cv=3, scoring="f1", n_jobs=-1)
        search.fit(x_train, y_train)
        tuned = search.best_estimator_
        m_after = calc_metrics(y_test, tuned.predict(x_test))
        print(f"  после F1={m_after['f1']}, params={search.best_params_}")

        results[name] = {"before": m_before, "after": m_after, "best_params": search.best_params_}

        if hasattr(tuned, "predict_proba"):
            scores = tuned.predict_proba(x_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, scores)
            roc_data[name] = {
                "fpr": fpr.tolist(), "tpr": tpr.tolist(),
                "auc": round(float(roc_auc_score(y_test, scores)), 4),
            }

        if m_after["f1"] > best[2]:
            best = (name, tuned, m_after["f1"])

    best_name, best_model, best_f1 = best
    print(f"\nлучшая: {best_name}, F1={best_f1}")

    joblib.dump(vec, config.TFIDF_PATH)
    joblib.dump(best_model, config.BEST_MODEL_PATH)
    payload = {"best_model": best_name, "results": results}
    config.METRICS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    config.ROC_DATA_PATH.write_text(json.dumps(roc_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, roc_data


def load_metrics():
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return None


def load_roc():
    if config.ROC_DATA_PATH.exists():
        return json.loads(config.ROC_DATA_PATH.read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    train_all()
