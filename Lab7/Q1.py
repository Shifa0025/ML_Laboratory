import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.metrics import r2_score
from sklearn.base import clone
def load_data():
    data=pd.read_csv("~/Downloads/simulated_data_multiple_linear_regression_for_ML.csv")
    x=["age","BMI","BP","blood_sugar","Gender"]
    y=["disease_score"]
    return data[x],data[y]

def main():
    x,y=load_data()
    clf = tree.DecisionTreeRegressor(max_depth=None,min_samples_split=2,random_state=0)
    kf=KFold(n_splits=10)
    base_pipeline = make_pipeline(
        MinMaxScaler(),
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    )
    r2_array1=[]
    r2_array2=[]
    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        y_train = y_train.replace({"Mine": 1, "Rock": 0}).astype(float)
        y_test = y_test.replace({"Mine": 1, "Rock": 0}).astype(float)
        fold_model = clone(base_pipeline)
        fold_model.fit(x_train, y_train)
        preds = fold_model.predict(x_test)
        r2=r2_score(y_test,preds)
        r2_array2.append(r2)

    print(f'{np.mean(r2_array2)}')
    print(f'{np.std(r2_array2)}')


if __name__ == "__main__":
    main()