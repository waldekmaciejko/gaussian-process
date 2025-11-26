
import numpy as np
import scipy.special as ss 

def repmat(xx, thirdDim):
    
    # duplicate the matrix, put the new dimmension
    # to the beginning example: arguments xx=[3,4], thirdDim=2
    # return [2, 3, 4]
    
    #xx=np.array([[1,2,3,4], [5,6,7,8], [9,10,11,12]])
    
    L, T = np.shape(xx)

    x_new = np.zeros((thirdDim, L, T))
    
    for i in range(thirdDim):
        x_new[i, :, :] = xx
        
    return x_new


def likelihoodOfMultigauss(x, mus, sigm, c):    

    # function compute of likelihood matrix x
    # to the multigaus model (mus, sigma, c)
    
    L, T = np.shape(x)
    M=np.size(c)
    
    X = np.transpose(repmat(x.transpose(), M), [2,1,0])
    Sigm = np.transpose(repmat(sigm, T), [1, 0, 2])
    Mu = np.transpose(repmat(mus, T), [1, 0, 2])
    
    lY = -0.5*np.sum(((X-Mu)*((X-Mu)/Sigm)),0)
    lcoi = np.log(2*np.pi)*(L/2)+0.5*np.sum(np.log(sigm), 0)
    lcoef = np.tile((np.log(c.T) - lcoi), [T, 1])
    
    # [nrOfInstances (frames), nrOfFeatures]
    YM = lcoef + lY
    
    # [nrOfInstances (frames)]
    Y = ss.logsumexp(YM, 1)
    
    return YM, Y
    
    