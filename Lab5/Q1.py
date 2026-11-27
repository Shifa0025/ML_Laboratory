import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def sigmoid(a):
     f=1/(1+np.exp(-a))
     return f

x=np.linspace(-10,10,100)
s=sigmoid(x).flatten()
fig,ax=plt.subplots()
ax.plot(x,s,color="black")
plt.show()