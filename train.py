
import numpy as np
import helper
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import norm
from sklearn.preprocessing import normalize 


def gmm(pathToMatrix: str="data/x.txt", 
        GRAPH: bool=True,
        verbose: bool=True,
        n_gaussians: int=16,
        n_iterattions: int=100,
        convergance_criteria: int=0.001,
        minimal_variance: int=4) -> list:
    
    """ Use EM (Expectation-Maximization) for build Gaussian Mixture Model - Universal Background Model. 
    The hypothetical data consist with 12 elements feature vector and 21864
    instances (12 MFCC x 21864 frames)
    The aim is to build 16 order GMM.

    The partial Gaussians can be analyse as the models of the abstract phonetical 
    units .
    
    To run example strictly call gmm() function.

    Args:
        pathToMatrix (str, optional): Path to text file with data. To read **numpy.loadtxt()** was used. Defaults to "x.txt".
        GRAPH (bool, optional): If true funston going to show plot of approaching to convergence boundary. Defaults to True.
        verbose (bool, optional): if false functions runs silently.
        n_gaussians (int, optional): Number of gaussians. Defaults to 16.
        n_iterattions (int, optional): Number of iterations. Defaults to 100.
        convergance_criteria (int, optional): Condition to evaluate convergance. Defaults to 0.001.
        minimal_variance (int, optional): Factor to set minimal step. Defaults to 4.

    Returns:
        LLR, mu, sigm, wei - loglikelihood ratio, means, variances, weights
    """    


    x = np.loadtxt(pathToMatrix)


    nr_of_features, inst_of_feat = np.shape(x)  # shape of data 
                                                # [instance x num of features vec]
    varL = np.var(x, axis=1)                    # variance of each column
    conv_criteria = convergance_criteria        # convergence criteria
    iT = n_iterattions
    No_of_Gaussians = n_gaussians
    M = No_of_Gaussians

    #   ******* initialization ******* 

    # mu[feature vector x GMM order] - take random vec column as mu initializer
    mu = x[:, (np.fix(np.fix((inst_of_feat-1)*np.random.rand(M))+1)).astype(int)]

    # sigm[feature vector x GMM order] - take random vec column as mu initializer
    sigm = np.tile(varL/(M**2), [M,1]).T
    wei = np.ones([M, 1])/M
    Vm = minimal_variance                                  # minimal variance factor

    minimum_sigma = np.tile(varL/((Vm**2)*2*M**2), [M, 1]).T

    lgam_m = np.zeros([inst_of_feat,M])     # probability of each (X:,t) 
                                            # to belong to the kth mixture
    lB = np.zeros([inst_of_feat, 1])        # log-likelihood
    lBM = np.zeros([inst_of_feat,M])        # log-likelihhod for separate mixtures

    old_LLH = -9e99;                          # initial log-likelihood

    # ******* START ITERATING
    res=[]
    itr_list=[]

    for itr in range(0,iT):
        #   1. estimation
        
        lBM, lB = helper.likelihoodOfMultigauss(x, mu, sigm, wei)
        LLH = np.mean(lB);    
        
        if (verbose):
            print(f'Iteration {itr}. Actual log-likelihood: {LLH}')
        
        lgam_m = lBM - np.tile(lB, [M, 1]).T
        gam_m = np.exp(lgam_m);
        
        #   2. maximization
        
        sgam_m = np.sum(gam_m, 0); 
        new_wei = np.mean(gam_m, 0);   
        
        
        # means  
        # (convert gam_m and X to (L,M,T) and .* and then sum over T)
        mu_num = np.sum(np. \
                        transpose(helper. \
                                repmat(gam_m, nr_of_features), 
                                    [1, 0, 2]) * np. \
                            transpose(helper. \
                                    repmat(x, No_of_Gaussians), [2, 1, 0]), 0) 
        
        #tmp7 =  np.tile(sgam_m, [L, 1]) 
        new_mu = mu_num/np.tile(sgam_m, [nr_of_features, 1])
        
        # variance    
        sig_num = np.sum(np. \
                        transpose(helper. \
                                repmat(gam_m, nr_of_features), [1, 0, 2]) * 
                        np.transpose(helper.repmat(x*x, M), [2,1,0]), 0)
        
        new_sigm = sig_num/np.tile(sgam_m, [nr_of_features, 1]) - new_mu**2
        
        # limit variance
        new_sigm = np.amax([new_sigm, minimum_sigma], 0)    
        
        res.append(LLH)   
        itr_list.append(itr) 
        
        if (old_LLH>=(LLH - conv_criteria)):
            
            if (verbose):
                print(f'Convergence after {itr} iterations')
            
            if GRAPH:
                matplotlib.rcParams.update({'font.size': 24 })
                plt.figure(1)
                plt.plot(itr_list, res, '8-')  
                plt.axhline(LLH - conv_criteria, xmin=0, 
                            xmax=(itr+5), 
                            color='r', 
                            ls='--', lw=1)
                plt.ylim([-13,-12.1])
                plt.xlabel("Nr iteration")
                plt.ylabel("Convergance")
                plt.grid(axis='both')
                plt.show()             
                
                linX = np.linspace(-10, 10, inst_of_feat) 
                plt.figure(2)
                    
                for nr_feature in range(0, nr_of_features):  
                    
                    plt.subplot(4, 3, nr_feature+1)
                    plt.hist(x[nr_feature, :], 100, density=True)
                
                    for gmm_id in range(0, No_of_Gaussians):                                              
                        plt.plot(linX, 
                                norm.pdf(linX, 
                                        mu[nr_feature, gmm_id], 
                                        sigm[nr_feature, gmm_id]))  
                
                        plt.xlim(-12*sigm[nr_feature, gmm_id], 
                                12*sigm[nr_feature, gmm_id])    
                        plt.title(f"Number of vectors {nr_feature+1}")                     
            
            return LLH, mu, sigm, wei
            #sys.exit()
                
        else:
            old_LLH = LLH
            mu = new_mu
            sigm = new_sigm
            wei = new_wei

if __name__ == "__main__":    
    
    llr, mu, sigma, weights = gmm()