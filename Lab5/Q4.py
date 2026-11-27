import numpy as np


def lasso(theta):
    penalty=np.sum(np.square(theta))
    return penalty

def ridge(theta):
    penalty=np.sum(np.abs(theta))
    return penalty

theta=np.array([[2],
                [3],
                [3]])
print(lasso(theta))
print(ridge(theta))