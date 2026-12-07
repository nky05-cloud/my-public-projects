from contextlib import redirect_stdout
from io import StringIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clean import FEATURES, OUTPUT, ROOT, TARGET


SEED = 42
LABELS = ["적음", "많음"]
CATEGORICAL = list(FEATURES[:2])
NUMERIC = list(FEATURES[2:])
RESULTS = ROOT / "results"


def build_pipeline(model):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", numeric, NUMERIC),
    ])
    return make_pipeline(preprocess, model)


def train():
    data = pd.read_csv(OUTPUT, encoding="utf-8-sig")
    X, y = data[list(FEATURES)], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    candidates = {
        "로지스틱 회귀": build_pipeline(LogisticRegression(random_state=SEED)),
        "은닉층 MLP": build_pipeline(MLPClassifier(
            hidden_layer_sizes=(16,), solver="lbfgs", alpha=1.0,
            max_iter=1000, random_state=SEED,
        )),
    }
    scores = {
        name: cross_val_score(model, X_train, y_train, cv=5).mean()
        for name, model in candidates.items()
    }
    selected = max(scores, key=scores.get)
    models = {"다수 클래스 기준선": DummyClassifier(strategy="most_frequent"), **candidates}
    print(f"seed={SEED}, 훈련 {len(X_train)}행, 테스트 {len(X_test)}행")
    print("모델 | 훈련 정확도 | 테스트 정확도 | 훈련 5겹 교차검증 평균")
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv_score = f"{scores[name]:.3f}" if name in scores else "-"
        print(f"{name} | {model.score(X_train, y_train):.3f} | "
              f"{model.score(X_test, y_test):.3f} | {cv_score}")

    model = models[selected]
    predictions = model.predict(X_test)
    print(f"앱 모델: {selected}")
    print("혼동행렬 · 행은 실제, 열은 예측 · 순서: 적음, 많음")
    print(confusion_matrix(y_test, predictions, labels=LABELS))
    examples = X_test.assign(실제=y_test, 예측=predictions)
    wrong = examples.loc[examples["실제"] != examples["예측"]]
    wrong.to_csv(RESULTS / "wrong_examples.csv", index=False, encoding="utf-8-sig")
    print(f"오분류 {len(wrong)}건")

    joblib.dump({
        "model": model,
        "numeric_ranges": {column: (X_train[column].min(), X_train[column].max())
                           for column in NUMERIC},
        "categories": {column: sorted(X_train[column].unique()) for column in CATEGORICAL},
    }, RESULTS / "model.joblib")


if __name__ == "__main__":
    if not OUTPUT.is_file():
        raise SystemExit("data/clean.csv가 없습니다. 먼저 python clean.py를 실행하세요.")
    RESULTS.mkdir(exist_ok=True)
    captured = StringIO()
    with redirect_stdout(captured):
        train()
    output = captured.getvalue()
    (RESULTS / "train_log.txt").write_text(output, encoding="utf-8")
    print(output, end="")
