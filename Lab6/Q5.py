import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import fetch_openml
from sklearn.utils import shuffle
from sklearn.model_selection import KFold

def load_data():
    x,y=fetch_openml(data_id=40,return_X_y=True)
    x_shuffled,y_shuffled=shuffle(x,y,random_state=42)
    return x_shuffled,y_shuffled

def Kfold(x,k):
    size=len(x)
    f_size= size//k
    folds=[]
    indices=np.arange(size)
    for i in range(k):
        a=i*f_size
        b=(i+1)*f_size
        test_indx=indices[a:b]
        train_indx=np.concatenate([indices[:a],indices[b:]])
        folds.append((test_indx,train_indx))
    return folds

def main():
    x,y=load_data()
    kf=Kfold(x,10)
    model=LogisticRegression()
    scaler=MinMaxScaler()
    r2_array=[]
    for test_ind,train_ind in kf:
        x_train,y_train=x.iloc[train_ind],y.iloc[train_ind]
        x_test,y_test=x.iloc[test_ind],y.iloc[test_ind]
        y_train = y_train.cat.rename_categories({"Mine": 1, "Rock": 0})
        y_test = y_test.cat.rename_categories({"Mine": 1, "Rock": 0})
        scaler.fit(x_train)
        x_train_norm=scaler.transform(x_train)
        x_test_norm=scaler.transform(x_test)
        model.fit(x_train_norm,y_train)
        y_pred = model.predict(x_test_norm)
        r2=r2_score(y_test,y_pred)
        r2_array.append(r2)
    r2_array=np.array(r2_array)
    print("The following results is using the KFold from scratch")
    print(np.mean(r2_array))
    print(np.std(r2_array))

def main1():
    x, y = load_data()
    # print(x)
    kf = KFold(n_splits=10)
    model = LogisticRegression()
    scaler=MinMaxScaler()
    r2_array = []

    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        y_train = y_train.cat.rename_categories({"Mine": 1, "Rock": 0})
        y_test = y_test.cat.rename_categories({"Mine": 1, "Rock": 0})
        x_train_norm = scaler.fit_transform(x_train)
        x_test_norm = scaler.transform(x_test)
        model.fit(x_train_norm, y_train)
        y_pred = model.predict(x_test_norm)
        r2 = r2_score(y_test, y_pred)
        r2_array.append(r2)
    print ("The following results are using scikit learn KFold method")
    print(f'{np.mean(r2_array)}')
    print(f'{np.std(r2_array)}')

if __name__ == "__main__":
    main()
    main1()
