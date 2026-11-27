import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    data=pd.read_csv("~/Downloads/simulated_data_multiple_linear_regression_for_ML.csv")
    x=["age","BMI","BP","blood_sugar","Gender"]
    y=["disease_score"]
    return data[x],data[y]

def standardize(data):
    mean=0
    sd=1
    z =(data-mean)/sd
    return z

def main():
    x,y=load_data()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=999)
    x_train_standardized=standardize(x_train)
    x_test_standardized=standardize(x_test)
    print(f'{x_train_standardized}\n')
    print(f'{x_test_standardized}\n')

if __name__=="__main__":
    main()