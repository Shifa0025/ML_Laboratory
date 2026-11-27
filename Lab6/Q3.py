from sklearn.datasets import fetch_openml
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.utils import shuffle
import numpy as np
import pandas as pd
import seaborn as sns

def load_data():
    x,y=fetch_openml(data_id=40,return_X_y=True)
    x_shuffled,y_shuffled=shuffle(x,y,random_state=42)
    return x_shuffled,y_shuffled

def main():

    x,y=load_data()
    f=KFold(n_splits=10)
    model=LogisticRegression()
    scaler=StandardScaler()
    count=1
    r2_array=[]
    for train_index, test_index in f.split(x):
        x_train,y_train=x.iloc[train_index],y.iloc[train_index]
        x_test,y_test=x.iloc[test_index],y.iloc[test_index]
        y_train=y_train.cat.rename_categories({"Mine":1,"Rock":0})
        y_test=y_test.cat.rename_categories({"Mine":1,"Rock":0})
        scaler.fit(x_train)
        x_train_scaled = scaler.transform(x_train)
        x_test_scaled = scaler.transform(x_test)
        model.fit(x_train_scaled, y_train)
        y_pred=model.predict(x_test_scaled)
        r2=r2_score(y_test,y_pred)
        print(f' Fold {count}  gives r2 score: {r2}')
        count+=1
        r2_array.append(r2)
    r2_array=np.array(r2_array)
    print(np.mean(r2_array))
    print(np.std(r2_array))

if __name__=="__main__":
    main()

