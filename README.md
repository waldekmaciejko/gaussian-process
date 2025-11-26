Simple implementation of Expectation-Maxmimization iterative algorithm algorithm applied to train Gaussian Mixtrure Model. It iterative finds local maximum likelihood, estimates parameters of model: means, variances and weights. The algoritm has two main steps: <br>
***E*** - estimates current likelihood <br>
**M**  - compute new parameters to maximize expected loglikelihood found on the E step. <br><br>
Example of path to convergence ploted with **gmm()** function.<br><br>
<img src="png/gmm-plot.png" width="600">


