import numpy as np
from aux import ReLU,sigmoid

class MyFFNN:
    """FFNN with one hidden layer of h nodes, d as input
     dimension, ReLU as activation function and sigmoid output"""
    def __init__(self, h:int, d:int, seed:int,step:float):
        self.h = h
        self.d = d
        self.seed = seed
        self.step = step

        rng = np.random.default_rng(seed)

        self.w1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
        self.b1 = np.zeros((h,1), dtype=float)

        self.w2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
        self.b2 = np.zeros((1,1),dtype=float)

    def forward(self,X_sample):
        """Given the sample, it returns the scores of the nodes (no sigmoid
        applied yet) as z1,z2"""
        z1 = (self.w1 @ X_sample)+self.b1
        z2 = (self.w2 @ ReLU(z1))+self.b2
        return z1,z2

    

    def backprop(self,x,z1,z2,y):
        """Given the logits of the network it calculates the gradients on a single 
         sample of w1,b1,w2,b2"""
        delta_2 = sigmoid(z2)-y
        delta_1 = (np.transpose(self.w2)@delta_2)*(np.where(z1>0,1,0))
        return {
            "g_w1":delta_1 @ np.transpose(x),
            "g_b1":delta_1,
            "g_w2":delta_2 @ np.transpose(ReLU(z1)),
            "g_b2":delta_2
        }

    def GD(self, gw1,gb1,gw2,gb2):
        """Updates the parameters with GD"""
        self.w1 = self.w1-self.step*gw1
        self.w2 = self.w2-self.step*gw2
        self.b1 = self.b1-self.step*gb1
        self.b2 = self.b2-self.step*gb2
