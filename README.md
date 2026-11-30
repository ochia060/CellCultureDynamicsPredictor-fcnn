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
### Optimal hyperparameters
The optimal values found for the hyperparameters hidden_layers, activation, learning_rate, batch_size, and weight_decay
are summarized below in Table X.

Table X. Optimal hyperparameter values for the neural network
|Hyperparameter|Optimal Value|
|--------------|-------------|
|Hidden layers |(16, 32, 64, 32, 16)|
|Activation    |tanh         |
|Learning rate |0.001        |
|Batch size    |1024         |
|Weight decay  |0            |


### Weight decay
The optimal weight decay value was found to be 0.01. This value was chosen based on comparison of the average NRMSE 
values for all target parameters across a 4-fold cross validation, where the weight decay value corresponding to the 
lowest average NRMSE value was chosen as the optimal parameter. The results of this comparison are compiled below in 
Table XX.

Table X. Average NRMSE and mean training time for weight decay values
|Weight Decay|Average NRMSE|Mean Training Time (s)|
|------------|-------------|----------------------|
|0           |0.38170      |21.13292              |
|0.00001     |0.38170      |22.27831              |
|0.0001      |0.38170      |21.44416              |
|0.001       |0.38171      |21.75265              |
|0.01        |0.38162      |21.60993              |

From this table, it can be seen that the average NRMSE for each weight value is very similar, differing by 0.0002% 
at most. This can also be seen graphically in Figure X.

This figure shows the mean NRMSE values for each target parameter (growth, death, and production rate) with increasing 
weight decay value. Although the mean NRMSE is different for each target parameter, the general trend for each is the
same, where there is very little change in vale with a change in weight decay.\

The small difference in weight decay values (0.0002% difference) may be attributed to random system noise, therefore for
the purpose of simplicity, a weight decay value of 0 was used as the optimal in the optimal model of the neural network.\

The training time between the different weight decay values was also compared

## Comparison with optimized polynomial regression model
The optimal polynomial degree was found to be 4, which was selected based on comparison of the average NRMSE values for 
all target parameters across a 4-fold cross validation. The polynomial degree corresponding to the lowest average NRMSE 
value was selected as the optimal parameter. The results of this comparison are compiled in Table X.

Table X. Average NRMSE and mean training time for different polynomial degrees
|Polynomial Degree|Average NRMSE|Mean Training Time (s)|
|-----------------|-------------|----------------------|
|1                |0.60414      |0.00768               |
|2                |0.49136      |0.02766               |
|3                |0.43733      |0.16209               |
|4                |0.41303      |0.53469               |

