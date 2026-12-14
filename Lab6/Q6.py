from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    OrdinalEncoder,
    OneHotEncoder,
    LabelEncoder
)
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd

def load_data():
    data=pd.read_csv('breast_cancer.csv',header=None)
    x=data.drop(data.columns[9])
    y=data[data.columns[9]]
    return x,y

def main():
    x,y=load_data()
    imputer = SimpleImputer(strategy='most_frequent')
    x_imputed=pd.DataFrame(imputer.fit_transform(x))
    ord_cols=np.array([ 0,
                        1,
                        2,
                        3])
    print(ord_cols)
    ordinal_categories = [
        ['10-19', '20-29', '30-39', '40-49',
         '50-59', '60-69', '70-79', '80-89', '90-99'],

        ['0-4', '5-9', '10-14', '15-19',
         '20-24', '25-29', '30-34', '35-39',
         '40-44', '45-49', '50-54'],

        ['0-2', '3-5', '6-8', '9-11',
         '12-14', '15-17', '18-20', '21-23', '24-26'],

        [1, 2, 3]
    ]
    ordinal_encoder = OrdinalEncoder()
    ordinal=ordinal_encoder.fit_transform(x_imputed[ord_cols])
    x_ordinal=pd.DataFrame(ordinal,columns= ord_cols)
    print(x_ordinal)





if __name__ == "__main__":
    main()