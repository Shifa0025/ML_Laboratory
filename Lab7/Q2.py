from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,classification_report
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def load_data():
 sonar_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
 data=pd.read_csv(sonar_url,header=None)
 x=data.iloc[:,:-1].to_numpy(dtype=float)
 y=data.iloc[:,-1].to_numpy()
 return x,y

def main():
    x,y=load_data()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
    model=DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(x_train,y_train)
    y_pred=model.predict(x_test)
    accuracy=accuracy_score(y_test,y_pred)
    print("Accuracy:",accuracy)
    cr=classification_report(y_test,y_pred)
    print("classification_report:",cr)

if __name__=="__main__":
    main()