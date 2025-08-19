import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

def linear_regression(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    reg = LinearRegression()

    X_train_s = scaler.fit_transform(X_train)
    reg.fit(X_train_s, y_train)
    
    X_test_s = scaler.fit_transform(X_test)
    score = reg.score(X_test_s, y_test)
    print(f"Linear Regression Accuracy: {score:.2%}")

    return

def random_forest(X_train, X_test, y_train, y_test):
    forest = RandomForestRegressor()
    forest.fit(X_train, y_train)

    score = forest.score(X_test, y_test)
    print(f"Default RF Accuracy: {score:.2%}")

    params = {'n_estimators': [30, 50, 100]}

    grid_search = GridSearchCV(forest, params, cv=5, scoring="neg_mean_squared_error", return_train_score=True)
    grid_search.fit(X_train, y_train)
    best_params = grid_search.best_estimator_
    score = best_params.score(X_test, y_test)
    print(f"Grid RF Accuracy: {score:.2%}")

    return

def main():
    # LOAD AND PROCESS
    df = pd.read_csv("housing.csv")
    df.dropna(inplace=True)

    df.hist()
    plt.show()

    # FEATURE ENGINEERING
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="YlGnBu")
    plt.show()

    df['total_rooms'] = np.log(df['total_rooms'] + 1)
    df['total_bedrooms'] = np.log(df['total_bedrooms'] + 1)
    df['population'] = np.log(df['population'] + 1)
    df['households'] = np.log(df['households'] + 1)

    df.hist()
    plt.show()

    df = df.join(pd.get_dummies(df.ocean_proximity)).drop(['ocean_proximity'], axis=1)
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="YlGnBu")
    plt.show()

    sns.scatterplot(data=df, x='latitude', y='longitude', hue='median_house_value', palette='coolwarm')
    plt.show()

    df['bedroom_ratio'] = df['total_bedrooms'] / df['total_rooms']
    df['household_rooms'] = df['total_rooms'] / df['households']

    # LEARNING
    X = df.drop(['median_house_value'], axis=1)
    y = df['median_house_value']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    linear_regression(X_train, X_test, y_train, y_test)

    random_forest(X_train, X_test, y_train, y_test)

    return

if __name__ == '__main__':
    main()