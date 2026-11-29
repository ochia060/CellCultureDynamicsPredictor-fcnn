# Code Design
## Weight decay optimization
After optimization of hidden layers, activation, learning rate, and batch size, the weight decay was optimized. 
Weight decay optimization happens through the class ModelC, which tests weight decay values of 0, 0.01, 0.001, 0.0001, 
and 0.00001 using a four-fold cross validation method. The hyperparameters previously optimized are kept constant 
during this process.

## Polynomial regression optimization and modeling
A polynomial regression model was created and optimized for comparison with the neural network.
The polynomial regression model is created through the class PolynomialRegression

# Analysis
## Weight decay


## Comparison with optimized polynomial regression model
A polynomial regression model was optimized for comparison to the neural network, where it was found that a degree 
of 4 gives the best fit.

In comparison to the ideal neural network model found, the polynomial regression model trains at a faster rate,
however has an overall larger average NRMSE.
# NeuralNetwork
# NeuralNetwork
