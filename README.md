## Code Design
### Weight decay optimization
After optimization of hidden layers, activation, learning rate, and batch size, the weight decay was optimized. 
Weight decay optimization happens through the class ModelC, which tests weight decay values of 0, 0.01, 0.001, 0.0001, 
and 0.00001 using a four-fold cross validation method. The hyperparameters previously optimized are kept constant 
during this process.

### Polynomial regression optimization and modeling
A polynomial regression model was created and optimized for comparison with the neural network.
The polynomial regression model is created through the class PolynomialRegression

## Analysis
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
same, where there is very little change in vale with a change in weight decay.

The small difference in weight decay values (0.0002% difference) may be attributed to random system noise, therefore for
the purpose of simplicity, a weight decay value of 0 was used as the optimal in the optimal model of the neural network.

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


