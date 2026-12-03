import numpy as np
def sigmoid(z):
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )

def ReLU(z):
    return np.maximum(0.0, z)

def BCE(z,y):
        """Given a score and a label, it returns the binary cross entropy+reg"""
        return -(y*np.log(sigmoid(z))+(1-y)*np.log(1-sigmoid(z)))