## Code Design
### Weight decay optimization
Weight decay optimization is implemented through the weight_decay_optimization function. The purpose of this stage is
to investigate the effect of weight decay on neural network performance, while keeping the previously optimized 
hyperparameters constant.\
After the optimization stages for hidden layers, activation, learning rate, and batch size, have been completed, the 
optimal hyperparameters found are collected and passed to the optimization function, which tests weight decay values of 
0, 0.01, 0.001, 0.0001, and 0.00001 using a 4-fold cross validation method.\
This stage is important for combining the optimal parameters found to establish the final neural network configuration.

### Polynomial regression modeling and optimization
Polynomial regression modeling and optimization is carried out through the classes PolynomialRegression and ModelC.
Polynomial degrees of 1, 2, 3, and 4 are tested and compared based on the lowest average NRMSE, from which the optimal 
degree is chosen.\
This stage compares an optimized polynomial regression model against the optimal neural network model. 
The results of polynomial optimization provide an alternative modeling approach against which the neural network's predictive
performance may be assessed. 


## Analysis
### Hyperparameter optimization
The neural network hyperparameters were optimized to identify a model capable of accurately predicting the specific 
growth rate, specific death rate, and the specific production rate from the seven input variables. The optimization
considered five hyperparameters: hidden_layers, activation, learning_rate, batch_size, and weight_decay. Model
performance was evaluated using the normalized root mean squared error (NRMSE), where a lower value indicates 
better predictive performance.The optimal values found for the hyperparameters are summarized below in Table X.

Table X. Optimal hyperparameter values for the neural network
|Hyperparameter|Optimal Value|
|--------------|-------------|
|Hidden layers |(32, 32, 32) |
|Activation    |tanh         |
|Learning rate |0.001        |
|Batch size    |1024         |
|Weight decay  |0            |

Hyperparameter search was conducted sequentially where each group of hyperparameters was optimized while the remaining 
parameters were held constant. This was done to reduce the number of models required to be trained while allowing the 
influence of individual parameters to be investigated.\

The initial architecture and activation-function search considered 25 different hidden-layer configurations, and 4 
activation functions (sigmoid, tanh, relu, leakyrelu), resulting in 100 combinations. The architectures included networks
with different numbers of hidden layers and neurons to investigate the effect of network complexity on predictive 
performance. This allowed both simple and more complex network configurations to be evaluated.\
Following the initial search, the learning rate and batch size were optimized independently. Five learning rates 
(0.0001, 0.0003, 0.001, 0.003, 0.01) were investigated, where the different values were distributed across several
orders of magnitude to examine the effect of smalller and larger weight updates during training. Five batch sizes 
(256, 512, 1024, 2048, 4096) were considered to evaluate the influence of batch size on gradient estimation, training 
efficiency, and predictive performance. Finally, five weight decay values (0, 0.01, 0.001, 0.0001, 0.00001) were tested, 
allowing analysis of weight decay on model performance.\

Overall, the initial optimization evaluated 100 architecture and activated combinations, 5 learning rate values, 
5 batch size values, and 5 weight decay values. This resulted in 115 distinct parameter configurations, each trained 
for 300 epochs.\

The initial arhitecture and activation function search identified an activation function of tanh and a hidden layer
architecture of (64, 64, 64, 32, 16, 8) as the best performing combination among the configurations tested. A smaller 
architecture, however, consisting of 3 hidden layers with 32 neurons each (32, 32,32) was chosen for the final model 
configuration instead. This is because the smaller architecture reduced model complexity while retaining the capacity 
to represent nonlinear relationships in the dataset.

The mean NRMSE for the (64, 64, 64, 32, 16, 8) architecture was found to be 0.3733, while the mean NRMSE for the 
(32, 32,32) architecture was found to be 0.37377, resulting in a 0.13% difference. Because both architectures resulted 
in similar mean NRMSE values, the smaller one of (32, 32, 32) was chosen for simplicity. A smaller architecture reduces 
the number of trainable parameters, and could reduce the risk of overfitting.



### Weight decay
The optimal weight decay value was found to be 0.0. This value was chosen based on comparison of the average NRMSE 
values for all target parameters across a 4-fold cross validation, while keeping the other neural network hyperparameters 
constant. The average NRMSE across the three target parameters (specific growth rate, specific death rate, and specific 
production rate) was calculated for each weight decay value, and the value corresponding to the lowest average NRMSE was 
chosen as the optimal value. The results of this comparison are compiled below in Table XX.

Table X. Average NRMSE and mean training time for weight decay values
|Weight Decay|Average NRMSE |Mean Training Time (s) |
|------------|--------------|-----------------------|
|0           |0.383682      |22.770705              |
|0.00001     |0.383682      |20.935114              |
|0.0001      |0.383683      |21.841018              |
|0.001       |0.383691      |22.434116              |
|0.01        |0.383789      |22.430567              |

The results indicate that weight decay has a negligible influence on the overall prediction error within the investigated
range. All average NRMSE values are very similar, differing by 0.028% between the largest and smallest values. 
The same trend can be observed in Figure X, which presents the mean NRMSE for each target parameter.

INSERT FIGURE

Although the NRMSE varies slightly between weight decay values, the changes are minimal for all three target parameters. 
Increasing the weight decay did not produce a meaningful improvement in prediction accuracy of the model. The average NRMSE
values obtained between weight decay values of 0.0 and 0.00001 were identical, indicating that these values produce
effectively equivalent results. Because of this, a weight decay value of 0.0 was selected for the final neural network model,
as this avoids introducing additional regularization when it does not provide a significant reduction in prediction error.\

The mean training times are also comparable across the five weight decay values, ranging from approximately 21 to 23 seconds.
Thus, a difference in weight decay value does not seem to have a significant impact on computational time either.

## Comparison with optimized polynomial regression model
The optimized polynomial regression model was evaluated to compare the predictive performance and computational time 
with those of the neural network. Polynomial degrees from 1 to 4 were investigated using 3-fold cross validation. 
The average NRMSE across the three target parameters was calculated and compared, and the degree corresponding to the
lowest average NRMSE was selected as the optimal. The results are presented in Table X.

Table X. Average NRMSE and mean training time for different polynomial degrees
|Polynomial Degree|Average NRMSE|Mean Training Time (s)|
|-----------------|-------------|----------------------|
|1                |0.00687      |0.07251               |
|2                |0.02573      |0.05940               |
|3                |0.10450      |0.05333               |
|4                |0.29924      |0.05067               |

The results show that increasing the polynomial degree improves prediction accuracy, indicated by the decreasing values 
for the average NRMSE. This result is also demonstrated in Figure X, which presents the mean NRMSE for each target parameter

INSERT FIGURE

When comparing the optimized polynomial regression model with the optimized neural network, it can be seen that the neural
network results in a larger average NRMSE 0f 0.37377 in comparison to 0.05067 for polynomial regression.



