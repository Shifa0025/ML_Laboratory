import numpy as np
import matplotlib.pyplot as plt

def sigmoid_derivative(x):
    g=1/(1+np.exp(-x))
    g1=1-g
    f=g*g1
    return f

x=np.linspace(-10,10,100)
y=sigmoid_derivative(x)
fig,ax=plt.subplots()
ax.plot(x,y)
plt.show()
