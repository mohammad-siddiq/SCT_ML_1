import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(path):
    return pd.read_csv(path)

def build_pipeline(numeric_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    # For this simple baseline, no categorical features are used
    model = Pipeline(steps=[
        ('num', numeric_transformer),
        ('lr', LinearRegression())
    ])
    return model

def main(args):
    df = load_data(args.data)
    # Use these features from the Kaggle dataset as baseline
    features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
    target = 'SalePrice'
    df = df.dropna(subset=[target])
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build pipeline (SimpleImputer + Scaler + LinearRegression)
    pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('lr', LinearRegression())
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print('MSE:', mean_squared_error(y_test, preds))
    print('R2:', r2_score(y_test, preds))

    if args.output:
        joblib.dump(pipeline, args.output)
        print('Saved model to', args.output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to train.csv')
    parser.add_argument('--output', type=str, default='model.joblib', help='Output model file')
    args = parser.parse_args()
    main(args)
