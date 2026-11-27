from math import log2

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
def load_data():
    data=pd.read_csv("~/Downloads/simulated_data_multiple_linear_regression_for_ML.csv")
    x = ["age", "BMI", "BP", "blood_sugar", "Gender"]
    y = ["disease_score"]
    return data[x], data[y]

def data_split(x,y):
    n=int(0.7*len(x))
    a=len(x)
    train_no=np.random.randint(0,a,n)
    x_train,y_train=x.iloc[train_no],y.iloc[train_no]
    x_test,y_test=x.drop(train_no),y.drop(train_no)
    return x_train,y_train,x_test,y_test

def hypothesis_test(x,theta):
    x1=x.to_numpy()
    #print(x1)
    x1=np.hstack((np.ones((len(x),1)),x1))
    #print(x1)
    nrows=x.shape[0]
    ncols=x.shape[1]
    y1=0
    l=[]
    for i in range(nrows):
        for j in range(ncols):
            p=theta[j]*x1[i][j]
            y1+=p
        l.append(y1)
    return l
def difference_test(l,y):
    l1=[]
    y1=y.to_numpy()
    nrows=y1.shape[0]
    ncols=y1.shape[1]
    for i in range(nrows):
            d=l[i]-y1[i][0]
            l1.append(d)
    return l1
def cost_function(x,l1):
    x1=x.to_numpy()
    ncols=x1.shape[1]
    j=0
    for i in range(ncols):
            j+=((l1[i])**2)
    return j*0.5
def find_theta(theta,x,l1):
    x1=x.to_numpy()
    ncols=x1.shape[1]
    nrows=x1.shape[0]
    alpha=1e-6
    l3=[]
    for j in range(ncols):
     for i in range(nrows):
            theta[j]=theta[j]-(alpha*l1[j]*x1[i][j])
     l3.append(theta[j])
    return l3
def convergence(theta,x,y,l1,j1,stop=0.001):
    while True:
        theta=find_theta(theta,x,l1)
        h=hypothesis_test(x,theta)
        l1 = difference_test(h, y)
        j2 = cost_function(x, l1)
        print(j2)
        #print(j2 - j1)

        #if j2-j1<stop:
            #print(j2 - j1)
            #return theta
        #print(j1)
        #print(j2-j1)
        #if j2-j1<stop:
            #return theta
        #else:
            #j1=j2
        #print(j1)


def main():
    x,y=load_data()
    #print(x)
    #print(y)
    x_train,y_train,x_test,y_test=data_split(x,y)
    #print(x_train)
    theta=np.array([[0],
                    [0],
                    [0],
                    [0],
                    [0]])
    h_pred=hypothesis_test(x_train,theta)
    y_pred=[float(i[0]) for i in h_pred]
    #print(y_pred)
    d=difference_test(y_pred,y_train)
    diff=[float(i) for i in d]
    #print(diff)
    t=find_theta(theta,x_train,diff)
    theta1=[float(i[0]) for i in theta]
    #print(theta1)
    j1=cost_function(x_train,diff)
    #print(j1)
    t=convergence(theta,x_train,y_train,y_pred,j1)
    pt=[float(i[0]) for i in t]
    #print(opt)
    #r2 = r2_score(y_test,y_pred)
    #print(r2)



if __name__ == "__main__":
    main()