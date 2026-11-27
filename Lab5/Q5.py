from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso,Ridge
import pandas as pd
def load_data():
   data=pd.read_csv("~/Downloads/data.csv")
   x=["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean", "concave points_mean","symmetry_mean","fractal_dimension_se","radius_worst", "texture_worst" ,"perimeter_worst" ,"area_worst", "smoothness_worst", "compactness_worst","concavity_worst" ,"concave points_worst","symmetry_worst" ,"fractal_dimension_worst"]
   y=["diagnosis"]
   return data[x],data[y]

def main():
    x,y=load_data()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=999)
    y_train=y_train.replace({'B':0,'M':1}).astype(float)
    y_test=y_test.replace({'B':0,'M':1}).astype(float)
    scaler = StandardScaler()
    scaler.fit(x_train)
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model1=Lasso(alpha=0.5)
    model1.fit(x_train_scaled,y_train)
    y_pred1=model1.predict(x_test_scaled)
    print(mean_squared_error(y_test,y_pred1))


    model2=Ridge(alpha=0.5)
    model2.fit(x_train_scaled,y_train.values.ravel())
    y_pred2=model2.predict(x_test_scaled)
    print(mean_squared_error(y_test,y_pred2))

if __name__ == "__main__":
    main()