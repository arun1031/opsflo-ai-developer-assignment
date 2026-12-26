from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from preprocessing import TARGET, build_preprocessor

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def split(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def pipeline(model, columns):
    return Pipeline([("prep", build_preprocessor(columns)), ("model", model)])

def baseline_models(columns):
    return {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), columns),
        "Random Forest (default)": pipeline(RandomForestClassifier(n_estimators=100, random_state=42), columns),
    }

def tune_forest(X, y):
    grid = {"model__max_depth": [6, 8, 12, None],
            "model__min_samples_leaf": [1, 3, 5, 10],
            "model__class_weight": [None, "balanced"]}
    search = GridSearchCV(
        pipeline(RandomForestClassifier(n_estimators=200, random_state=42), X.columns),
        grid, scoring="f1", cv=CV, n_jobs=-1)
    search.fit(X, y)
    return search
