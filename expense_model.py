import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def prepare_data(df):
    df = df.dropna(subset=['Amount'])
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
    if 'Income' in df.columns:
        X = df[['Income']]
    else:
        X = pd.DataFrame({'Index': range(len(df))})
    y = df['Amount']
    return X, y

def train_models(df):
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return lr, rf

def predict(model, income_value):
    df = pd.DataFrame({'Income': [income_value]})
    return float(model.predict(df)[0])
