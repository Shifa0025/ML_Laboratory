import pandas as pd
import numpy as np
from sklearn.ensemble import BaggingClassifier,BaggingRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import mean_squared_error,accuracy_score,r2_score

def load_data():
    data = pd.read_csv("~/Downloads/simulated_data_multiple_linear_regression_for_ML.csv")
    x = ["age", "BMI", "BP", "blood_sugar", "Gender"]
    y = ["disease_score"]
    return data[x] , data[y]

def main():
    x,y=load_data()
    y=y.values.ravel()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
    model=BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=5,random_state=42),n_estimators=100)
    model.fit(x_train,y_train)
    y_pred=model.predict(x_test)
    r2=r2_score(y_test,y_pred)
    print("R2_Score:",r2)

if __name__=="__main__":
    main()