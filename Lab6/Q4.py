from sklearn.datasets import fetch_openml
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
import numpy as np
from sklearn.utils import shuffle
def load_data():
    x,y=fetch_openml(data_id=40,return_X_y=True)
    x_shuffled,y_shuffled=shuffle(x,y,random_state=42)
    return x_shuffled,y_shuffled

def normalize_fit(data):
    mini=np.min(data)
    maxi=np.max(data)
    return mini,maxi

def normalize(x,mini,maxi):
    n=(x-mini)/(maxi-mini)
    return n

def main1():
    x,y=load_data()
    #print(x)
    kf=KFold(n_splits=10)
    model=LogisticRegression()
    r2_array=[]

    for train_index, test_index in kf.split(x):
        x_train,x_test=x.iloc[train_index],x.iloc[test_index]
        y_train,y_test=y.iloc[train_index],y.iloc[test_index]
        y_train = y_train.cat.rename_categories({"Mine": 1, "Rock": 0})
        y_test = y_test.cat.rename_categories({"Mine": 1, "Rock": 0})
        for i in x_train.columns:
            mini,maxi=normalize_fit(x_train[i])
            x_train[i]=normalize(x_train[i],mini,maxi)
            x_test[i]=normalize(x_test[i],mini,maxi)
        model.fit(x_train,y_train)
        y_pred=model.predict(x_test)
        r2=r2_score(y_test,y_pred)
        r2_array.append(r2)
    r2_array=np.array(r2_array)
    print(f'with my normalization the r2_mean is :{np.mean(r2_array)}')
    print(f'with my normalization the r2_std is :{np.std(r2_array)}')

def main2():
    x, y = load_data()
    kf = KFold(n_splits=10)
    model = LogisticRegression()
    scaler=MinMaxScaler()
    r2_array = []
    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        y_train = y_train.cat.rename_categories({"Mine": 1, "Rock": 0})
        y_test = y_test.cat.rename_categories({"Mine": 1, "Rock": 0})
        x_train_norm=scaler.fit_transform(x_train)
        x_test_norm=scaler.transform(x_test)
        model.fit(x_train_norm,y_train)
        y_pred=model.predict(x_test_norm)
        r2=r2_score(y_test,y_pred)
        r2_array.append(r2)

    r2_array=np.array(r2_array)
    print(f'with scikit normalization the r2_mean is : {np.mean(r2_array)}')
    print(f'with scikit normalization the r2_std is : {np.std(r2_array)}')

def main3():
    x, y = load_data()
    kf = KFold(n_splits=10)
    model = LogisticRegression()
    r2_array = []
    for train_index, test_index in kf.split(x):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        y_train = y_train.cat.rename_categories({"Mine": 1, "Rock": 0})
        y_test = y_test.cat.rename_categories({"Mine": 1, "Rock": 0})
        model.fit(x_train,y_train)
        y_pred = model.predict(x_test)
        r2 = r2_score(y_test, y_pred)
        r2_array.append(r2)

    r2_array = np.array(r2_array)
    print(f'without data processing r2_mean is :{np.mean(r2_array)}')
    print(f'without data processing r2_std is :{np.std(r2_array)}')



if __name__=="__main__":
    main1()
    main2()
    main3()