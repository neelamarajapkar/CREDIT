import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score


def load_data(path='credit.csv'):
    return pd.read_csv(path)


def build_preprocessor(df, target_col='Approved'):
    X = df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    return preprocessor, numeric_cols, categorical_cols


def train_and_evaluate(df):
    target = 'Approved'
    df = df.copy()
    # Drop rows where target is missing
    df = df[df[target].notna()]

    preprocessor, num_cols, cat_cols = build_preprocessor(df, target_col=target)

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
        'GradientBoosting': GradientBoostingClassifier(random_state=42)
    }

    results = {}
    os.makedirs('models', exist_ok=True)

    # Fit preprocessor on training data
    preprocessor.fit(X_train)
    joblib.dump({'preprocessor': preprocessor, 'num_cols': num_cols, 'cat_cols': cat_cols}, 'models/preprocessor.joblib')

    for name, model in models.items():
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        results[name] = acc
        joblib.dump(pipe, f'models/{name}.joblib')
        print(f"Trained {name}: accuracy={acc:.4f}")

    with open('models/metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    print('Saved models to models/ and metrics to models/metrics.json')


if __name__ == '__main__':
    df = load_data('credit.csv')
    train_and_evaluate(df)
