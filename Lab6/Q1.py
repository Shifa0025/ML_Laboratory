import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    data=pd.read_csv("~/Downloads/simulated_data_multiple_linear_regression_for_ML.csv")
    x=["age","BMI","BP","blood_sugar","Gender"]
    y=["disease_score"]
    return data[x],data[y]

def normalize(data):
    mini=np.min(data)
    maxi=np.max(data)
    n=(data-mini)/(maxi-mini)
    return n

def main():
    x,y=load_data()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=999)
    x_train_norm=normalize(x_train)
    x_test_norm=normalize(x_test)
    print("The normalised train data is :\n",x_train_norm,"\n")
    print("The normalised test data is :\n",x_test_norm,"\n")

if __name__=="__main__":
    main()
