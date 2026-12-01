# Cell Culture Dynamics Predictor-fcnn
The objective of this project is to develop a fully connected neural network to predict the specific growth, death and 
production rate of cells based on seven input parameters. The dataset consists of 25,600 observations used to train and 
evaluate the model. To improve its predictive performance, different hyperparameters were investigated, including 
hidden-layer configurations, activation functions, learning rate, batch size and weight decay. Prediction accuracy and 
computational time were considered to select the optimal configuration. The performance of the neural network if 
compared with that of polynomial regression to evaluate the advantages and limitations of each modeling approach. 

## Highlights
- Developed a fully connected neural network to model cell culture dynamics. 
- Optimized the neural network hyperparameters. 
- Evaluated model accuracy and consistency with cross validation. 
- Compared neural network and polynomial regression models to assess their predictive performance. 

## Environment
- Python: 3.14.7 
- NumPy: 2.5.2 
- Pandas: 3.0.5 
- scikit-learn: 1.9.0 
- Torch: 2.13.0 
- Matplotlib: 3.11.0 

## Code Design
### Data loading and organization
When main.py is run, the entire dataset is loaded using the load_dataset() function defined in src/functions.py. The 
features and targets are defined in constants.py, allowing the user to modify said features and targets once if they 
wished to change the dataset being used or not to evaluate the impact of some of the features on the target. 
constants.py also allows to change the size of the dataset which is useful for small tests. To be read the data is 
converted into NumPy arrays. 

### Data preprocessing
The data is then standardized using StandardScaler from scikit-learn. This step is included in the 
FullyConnectedNeuralNetwork class defined in src/classes.py. It is necessary because the targets and features do not 
have the same units or scale for example temperatures will in this context hover around 34°-39 C while concentrations are 
expressed in mM, this results in the models being biased and attributing to temperature a heavier contribution to our 
targets when we actually wish to see the individual impacts of the features evaluated at the same weight.  It is done by 
calculating the mean of the variables and dividing it by their respective standard deviation. When the model is being 
tested the predicted values are standardized and then converted back to the original units.  

During the initial grid search, 80% of the data is used to train the model, 20% of it is kept for testing the model and 
comparing it to actual datapoints it hasn’t “seen” yet. The data is then converted into PyTorch tensors so it can be used 
by the neural network since it is the format it is compatible with. 

### Neural network training
All the models feature a neural network the information passes from the seven features variables through the hidden 
layers to the three predicted targets. Each neuron in a layer is connected to every neuron in the following layer. The 
number of hidden layers and the number of neurons in each layer can be modified to test different network architectures 
and so is their order for example we can test out (16,32) but we can also test out (32,16). The reason why multiple 
neurons are used is because different neurons can learn different combinations of the input information. For example, 
a neuron might assign a higher weight to temperature while another might do so for pH. By interconnecting them the 
information gets more complex is not evaluated in a vacuum.  

The training process is organized into batches using PyTorch's DataLoader. For each batch, the neural network calculates 
predictions and compares them with the actual target values using mean squared error (MSE). This measures the average 
squared difference between the predicted and actual values. The batch size can also influence the learning process, since 
smaller batches produce less consistent weight updates, while larger batches produce fewer, more stable updates during epochs.  

AdamW is an optimizer allowing to recalibrate the weight of connections to improve predictions and reduce errors  after each batch.  

### Determination of the number of epochs
The test_epochs() function is used to examine how training and validation losses change over time and determine a reasonable number of epochs (or how many times the data is read). This is important because because training too few epochs may prevent the model from learning sufficiently, while using an unnecessarily large number increases computational time without a significant improvement. 

The test_epochs() function is used to examine how training and validation losses change over time and determine a reasonable number of epochs (or how many times the data is read). This is important because because training too few epochs may prevent the model from learning sufficiently, while using an unnecessarily large number increases computational time without a significant improvement. 

A  neural network (32, 32, 32)  is trained for 1,000 epochs. The function records the training and validation losses and generates a graph showing both curves against the number of epochs.

### Initial model comparison and evaluation
The grid_search() function is used to compare neural networks with different hyperparameter combinations. It employs a 
fixed random state for reproducibility. To obtain a preliminary model the number of hidden layers is what we focused on 
25 different configurations. To reduce computation time, and since optimization of activation and other hyperparameters 
were to be done later either way, the weight decay, batch size and learning rate were kept constant. 

Model performance was evaluated using the root mean squared error (RMSE) and normalized root mean squared error (NRMSE). 
The NRMSE is calculated by dividing the RMSE by the interquartile range of the corresponding target variable in the testing 
dataset. This step can be analogous to the standardization and is done for the same reasons: accounting for the different 
ranges n numerical values of the targets.  

The average NRMSE across the three targets is used to rank the configurations. The 15 best configurations and their 
performance metrics are recorded. It also generates actual-versus-predicted plots and training and validation loss curves 
for the selected model. 

The chosen model for the next optimization step is then evaluated using 4-fold cross-validation. The complete dataset is 
divided into four parts, with the model trained on three parts and tested on the remaining part for each cross validation 
different sections of the datasets are used. The mean and standard deviation of RMSE and NRMSE are  calculated each time 
to assess how consistently the model performs. 

### Hidden layer and activation function optimization
The architecture of the neural network is defined through the "hidden_layers" parameter, which takes a tuple representing 
the number of neurons in each hidden layer. The FullyConnectedNeuralNetwork class uses this parameter to construct the 
network dynamically, allowing different architectures to be tested without modifying the class itself. 

An initial search space consists of 25 architectures with one to six hidden layers varying in the number of neurons per 
layer and their distribution throughout the network. These configurations allow networks of different sizes and complexities 
to be investigated.  

These architectures were tested with four activation functions: sigmoid, tanh, ReLU, and Leaky ReLU. Both hyperparameters 
are investigated simultaneously since the performance of an architecture may depend on the activation function used. The 
ParameterGrid function generates 100 combinations while keeping the learning rate, batch size, and weight decay constant. 

After selecting the optimal neural network, the optimize_hidden_layers_activation function investigates the individual 
influence of these two hyperparameters using 3 fold cross validation. By decreasing or increasing the number of neurons 
in each hidden layer of the optimal architecture while maintaining the same number of hidden layers five architectures 
are generated and the compared with the activation functions. 

RMSE, NRMSE and training time were recorded for each configuration along with the individual fold results, mean and 
standard deviation. 

### Learning rate & batch size optimization
After selecting the neural network architecture, the optimize_learning_rate_batch_size() function is used to investigate 
the influence of the learning rate and batch size on the model's prediction performance while keeping the other 
hyperparameters constant. This allows us to isolate the effect and actually draw a correlation between the hyperparameters 
and the effects observed. 

Five learning rates [0.0003, 0.001, 0.003, 0.006, 0.01] allows us to test out within the recommended range without having increments that
are too big and five batch sizes [128, 256, 512, 1024 ,2048] are tested these batch sizes were chosen because by doubling the batch size we
can see if we observe improvement each time and have a cutoff value (or a value where the prediction ability decreases. The learning rate 
controls how much the network's weights are adjusted after each batch for example a 0.0001 learning rate is slow but allows us to not 
overshoot compared to 0.01 which is a big step. The batch size determines how many observations are processed before these adjustments are
made. 


For each value, the model is evaluated using 3-fold cross-validation on the complete dataset. The complete dataset is 
divided into 3 parts, with the model trained on two parts and tested on the remaining part for each cross validation 
different sections of the datasets are used. The mean and standard deviation of RMSE and NRMSE are  calculated each time 
to assess how consistently the model performs.



### Weight decay optimization
Weight decay optimization is implemented through the weight_decay_optimization function. The purpose of this stage is
to investigate the effect of weight decay on neural network performance, while keeping the previously optimized 
hyperparameters constant.

After the optimization stages for hidden layers, activation, learning rate, and batch size, have been completed, the 
optimal hyperparameters found are collected and passed to the optimization function, which tests weight decay values of 
0, 0.01, 0.001, 0.0001, and 0.00001 using a 4-fold cross validation method.\
This stage is important for combining the optimal parameters found to establish the final neural network configuration.

### Polynomial regression modeling and optimization
Polynomial regression modeling is carried out through the class PolynomialRegression, and optimization is carried out
by the function optimize_polynomial_regression. Polynomial degrees of 1, 2, 3, and 4 are tested and compared based on 
the lowest average NRMSE, from which the optimal degree is chosen.

This stage compares an optimized polynomial regression model against the optimal neural network model. 
The results of polynomial optimization provide an alternative modeling approach against which the neural network's predictive
performance may be assessed. 


## Analysis
### Selection of number of epochs
A neural network with the architecture (32,32,32) was trained for 1,000 epochs using the complete dataset. As shown in the training and 
validation loss figure, both losses decreased rapidly during the first epochs, indicating that the network was learning to make more 
accurate predictions. After about 100 epochs, the improvement became slower, and the curve didn’t show much improvement between 200 and 300
epochs leading us to pick 300 epochs as it allowed to not pick too many of them which decreases computational time and allowed us to 
englobe enough values. 

Figure 1. Epoch loss
![epoch_loss.png](figures/epoch_loss.png)

Figure 2. Loss curve for the optimized model
![best_model_loss.png](figures/best_model_loss.png)



### Initial neural network comparison
The initial comparison was performed to identify a promising neural network architecture and activation function before 
investigating the remaining hyperparameters. The learning rate, batch size and weight decay were kept constant at 0.001, 
1024 and 0.0, respectively, so that the differences in prediction error could be attributed to the parameter being changed.
Table 1. shows the results from this comparison

Table 1. RMSE, NRMSE, and training time for candidate model hyperparameters
|activation|batch_size|hidden_layers           |learning_rate|weight_decay|Mean NRMSE         |Training Time [s] |RMSE - Specific Growth Rate [d^-1]|NRMSE - Specific Growth Rate [d^-1]|RMSE - Specific Death Rate [d^-1]|NRMSE - Specific Death Rate [d^-1]|RMSE - Specific Production Rate [pg cell^-1 d^-1]|NRMSE - Specific Production Rate [pg cell^-1 d^-1]|
|----------|----------|------------------------|-------------|------------|-------------------|------------------|----------------------------------|-----------------------------------|---------------------------------|----------------------------------|-------------------------------------------------|--------------------------------------------------|
|tanh      |1024      |(64, 64, 64, 32, 16, 8) |0.001        |0.0         |0.3733463600030023 |21.72630237485282 |0.025967847269268447              |0.38757980998908126                |0.0032272234450683186            |0.26893528708902653               |2.475218068851002                                |0.4635239829308993                                |
|tanh      |1024      |(32, 64, 64, 32, 16)    |0.001        |0.0         |0.37357965682400135|25.00747524993494 |0.026099482019355368              |0.3895445077515726                 |0.0032229431376039337            |0.2685785948003278                |2.470368734693354                                |0.46261586792010373                               |
|tanh      |1024      |(32, 64, 64, 64, 32, 16)|0.001        |0.0         |0.3736880463725763 |23.343719040974975|0.026002665195587943              |0.3880994805311633                 |0.00323586230475539              |0.2696551920629492                |2.4740725512361124                               |0.46330946652361654                               |
|tanh      |1024      |(32, 32, 32)            |0.001        |0.0         |0.37377281394861545|16.302933875005692|0.02607840818704195               |0.3892299729409246                 |0.003222239011244021             |0.2685199176036684                |2.475456063948693                                |0.46356855130125335                               |
|tanh      |1024      |(32, 64, 64, 32)        |0.001        |0.0         |0.37382022574662677|18.172488457988948|0.02604480719710953               |0.38872846562850044                |0.003236911683523932             |0.269742640293661                 |2.472364310836618                                |0.46298957131771873                               |
|tanh      |1024      |(64, 64, 32, 16)        |0.001        |0.0         |0.37405088895716343|23.766510667046532|0.025977788202695057              |0.38772818212977694                |0.003232983811828977             |0.2694153176524147                |2.4831489522568546                               |0.4650091670892986                                |
|leakyrelu |1024      |(32, 32, 32)            |0.001        |0.0         |0.37406016454238883|17.6583320829086  |0.025856901813591213              |0.38592390766554047                |0.0032526413767355747            |0.2710534480612979                |2.484184756387752                                |0.4652031379003281                                |
|relu      |1024      |(32, 32, 32)            |0.001        |0.0         |0.3742300688142948 |16.809056542115286|0.025851407612264635              |0.38584190466066615                |0.00325721964285725              |0.27143497023810415               |2.4853071904455692                               |0.46541333154411413                               |
|tanh      |1024      |(16, 32, 64, 32, 16)    |0.001        |0.0         |0.37447974037123927|20.5594155411236  |0.026272227107608424              |0.39212279265087197                |0.0032299772263465446            |0.269164768862212                 |2.467889862267385                                |0.4621516596006339                                |
|tanh      |1024      |(64, 64, 32, 16, 8)     |0.001        |0.0         |0.37469122997286447|22.056618915870786|0.026143335276252698              |0.39019903397392086                |0.0032321895137874513            |0.2693491261489543                |2.480566329109136                                |0.4645255297957184                                |
|tanh      |1024      |(16, 32, 32, 16)        |0.001        |0.0         |0.3748750180736869 |20.052771999966353|0.026264073547072397              |0.3920010977174984                 |0.0032386314182984177            |0.2698859515248681                |2.4710209465862274                               |0.4627380049786943                                |
|tanh      |1024      |(16, 32, 64, 32, 16, 8) |0.001        |0.0         |0.37504166180763043|20.537548332940787|0.026269011315522672              |0.3920747957540697                 |0.003250114923933194             |0.27084291032776614               |2.4681868716812354                               |0.4622072793410553                                |
|tanh      |1024      |(64, 32, 16)            |0.001        |0.0         |0.37523634609059825|16.892664334038273|0.026193508332791895              |0.39094788556405813                |0.0032445762879133528            |0.27038135732611274               |2.479788107337871                                |0.4643797953816238                                |
|tanh      |1024      |(32, 64, 32)            |0.001        |0.0         |0.3752391242065421 |17.88198829209432 |0.026152317518372017              |0.39033309728913457                |0.0032314612891159488            |0.2692884407596624                |2.4889517566082286                               |0.46609583457082937                               |
|tanh      |1024      |(16, 32, 16)            |0.001        |0.0         |0.37580435882594926|19.31635654112324 |0.02640509643949038               |0.3941059170073191                 |0.003222839790666478             |0.2685699825555398                |2.4816965247260407                               |0.4647371769149889                                |

According to the model ranking table, the configuration with the lowest average NRMSE used the architecture (64, 64, 64, 32, 16, 8) with 
the tanh activation function. Its average NRMSE was approximately 0.3733. However, a better candidate would be (32, 32, 32) with its 
simpler architecture with tanh that had an average NRMSE of 0.37377 and required only 16.30 seconds to train. This represents approximately
25% less training time, while the difference in NRMSE was only 0.00043. These results suggest that increasing the number of hidden layers 
does not necessarily lead to a large improvement in prediction accuracy. This architecture provides a good NRMSE in regards to the other 
choices and allows for less computational time. The selection would also depend on what the user values most absolute accuracy or 
computation time since there is a trade-off but in this case we considered the difference in NRMSE to not be as significant.


### Hyperparameter optimization
The neural network hyperparameters were optimized to identify a model capable of accurately predicting the specific 
growth rate, specific death rate, and the specific production rate from the seven input variables. The optimization
considered five hyperparameters: hidden_layers, activation, learning_rate, batch_size, and weight_decay. Model
performance was evaluated using the normalized root mean squared error (NRMSE), where a lower value indicates 
better predictive performance.The optimal values found for the hyperparameters are summarized below in Table 2.

Table 2. Optimal hyperparameter values for the neural network
|Hyperparameter|Optimal Value|
|--------------|-------------|
|Hidden layers |(32, 32, 32) |
|Activation    |tanh         |
|Learning rate |0.001        |
|Batch size    |1024         |
|Weight decay  |0            |

Hyperparameter search was conducted sequentially where each group of hyperparameters was optimized while the remaining 
parameters were held constant. This was done to reduce the number of models required to be trained while allowing the 
influence of individual parameters to be investigated.

The initial architecture and activation-function search considered 25 different hidden-layer configurations, and 4 
activation functions (sigmoid, tanh, relu, leakyrelu), resulting in 100 combinations. The architectures included networks
with different numbers of hidden layers and neurons to investigate the effect of network complexity on predictive 
performance. This allowed both simple and more complex network configurations to be evaluated.

Following the initial search, the learning rate and batch size were optimized independently. Five learning rates 
(0.0001, 0.0003, 0.001, 0.003, 0.01) were investigated, where the different values were distributed across several
orders of magnitude to examine the effect of smalller and larger weight updates during training. Five batch sizes 
(256, 512, 1024, 2048, 4096) were considered to evaluate the influence of batch size on gradient estimation, training 
efficiency, and predictive performance. Finally, five weight decay values (0, 0.01, 0.001, 0.0001, 0.00001) were tested, 
allowing analysis of weight decay on model performance.

Overall, the initial optimization evaluated 100 architecture and activated combinations, 5 learning rate values, 
5 batch size values, and 5 weight decay values. This resulted in 115 distinct parameter configurations, each trained 
for 300 epochs.

The initial arhitecture and activation function search identified an activation function of tanh and a hidden layer
architecture of (64, 64, 64, 32, 16, 8) as the best performing combination among the configurations tested. A smaller 
architecture, however, consisting of 3 hidden layers with 32 neurons each (32, 32,32) was chosen for the final model 
configuration instead. This is because the smaller architecture reduced model complexity while retaining the capacity 
to represent nonlinear relationships in the dataset.

The mean NRMSE for the (64, 64, 64, 32, 16, 8) architecture was found to be 0.3733, while the mean NRMSE for the 
(32, 32,32) architecture was found to be 0.37377, resulting in a 0.13% difference. Because both architectures resulted 
in similar mean NRMSE values, the smaller one of (32, 32, 32) was chosen for simplicity. A smaller architecture reduces 
the number of trainable parameters, and could reduce the risk of overfitting.

### Analysis of actual vs predicted values
The actual-versus-predicted plot was generated to examine how closely the selected neural network's predictions matched 
the known target values. The dashed line represents 1:1 ratio meaning that each predicted value is exactly equal to the 
real value, when datapoints are closer to the line we can infer a smaller prediction errors. This plot is shown below,
in Figure 3.

Figure 3. Actual vs predicted values of the optimized neural network model
![best_model_predictions.png](figures/best_model_predictions.png)

The death-rate predictions follow the line relatively closely, although some differences remain between the actual and 
predicted values as no model is perfect. The growth-rate and production-rate plots show greater scattering, particularly 
for larger target values. For some of these higher values, the model tends to predict lower values than the actual 
observations. This could be due to a lower number of  high target values present in the dataset and could be resolved by 
intentionally including a wide range of target values with enough weight however that would require more data collection 
which comes with its own costs.  

Overall, the plots indicate that the model can capture relationships between the input variables and the three target 
variables, but its prediction accuracy is not identical for all three outputs. This could be due to the fact that not all 
hyperparameters were optimized yet. 

### Cross validation of selected candidate model
The selected model was evaluated using 4-fold cross-validation to examine its performance across different portions of 
the dataset. The results are shown below in Table 3 and Table 4.

Table 3. 4-fold cross validation results for the selected candidate model
|Fold     |Target|RMSE                    |NRMSE|Training Time [s]|
|---------|------|------------------------|-----|-----------------|
|1        |Specific Growth Rate [d^-1]|0.025934047135455204    |0.3870753303799284|15.25673337513581|
|1        |Specific Death Rate [d^-1]|0.0031854538222916926   |0.26545448519097437|15.25673337513581|
|1        |Specific Production Rate [pg cell^-1 d^-1]|2.460715949187747       |0.46373916592466374|15.25673337513581|
|2        |Specific Growth Rate [d^-1]|0.026201516071234828    |0.39699266774598224|15.092653500149027|
|2        |Specific Death Rate [d^-1]|0.0032358891020046435   |0.2941717365458767|15.092653500149027|
|2        |Specific Production Rate [pg cell^-1 d^-1]|2.410631138703255       |0.4591459718495795|15.092653500149027|
|3        |Specific Growth Rate [d^-1]|0.026298431114202866    |0.3984610774879222|14.884234667057171|
|3        |Specific Death Rate [d^-1]|0.003182289969791663    |0.2651908308159719|14.884234667057171|
|3        |Specific Production Rate [pg cell^-1 d^-1]|2.427696051830896       |0.4546034458744247|14.884234667057171|
|4        |Specific Growth Rate [d^-1]|0.025732349593049056    |0.3898840847431675|14.797168416902423|
|4        |Specific Death Rate [d^-1]|0.003200848818176318    |0.32008488181763184|14.797168416902423|
|4        |Specific Production Rate [pg cell^-1 d^-1]|2.4519884656529882      |0.4608784297078123|14.797168416902423| 

Table 4. Mean RMSE, mean NRMSE, and standard deviation of RMSE and NRMSE for target parameters.
Target   |RMSE_Mean|RMSE_SD                 |NRMSE_Mean|NRMSE_SD|
|---------|---------|------------------------|----------|--------|
|Specific Death Rate [d^-1]|0.003201120428066079|2.4555808238194902e-05  |0.2862254835926137|0.02635332222062582|
|Specific Growth Rate [d^-1]|0.02604158597848549|0.0002573835031922678   |0.3931032900892501|0.005493411984171257|
|Specific Production Rate [pg cell^-1 d^-1]|2.437757901343722|0.022852301039061603    |0.45959175333912006|0.0038270310394712902| 

The average NRMSE values were approximately 0.3931 for growth rate, 0.2862 for death rate and 0.4596 for production rate. 
Death rate had the lowest normalized error, while production rate had the highest. The standard deviations (SD) of NRMSE 
were approximately 0.0055, 0.0264 and 0.0038 for growth, death and production, respectively. Which could explain why 
the average NRMSE was low for the death rate as indicates the SD the NMRSE were not consistent and so their average would 
be influenced by the general trend.

### Impact of hidden layers on model error
The impact of the number of neurons in each hidden layer was investigated using 3-fold cross validation while keeping the 
other neural network hyperparameters constant. The average NRMSE across the three target parameters was calculated for each 
architecture. The results of this comparison are compiled below in Table 5.

Table 5. Average NRMSE and mean training time for different hidden layer configurations
|Hidden Layers|Average NRMSE|Mean Training Time (s)|
|-------------|-------------|----------------------|
|(8, 8, 8)|0.38776|15.79|
|(16, 16, 16)|0.38293|16.04|
|(32, 32, 32)|0.38439|16.71|
|(64, 64, 64)|0.38544|18.87|
|(128, 128, 128)|0.38830|23.45|

The results indicate that increasing the number of neurons in each hidden layer does not necessarily improve the prediction 
accuracy of the model. The lowest average NRMSE was obtained for the (16, 16, 16) architecture, while the highest was obtained 
for the (128, 128, 128) architecture.
Although the (16, 16, 16) architecture resulted in a lower average NRMSE than the (32, 32, 32) architecture, the difference was 
only 0.38%. Because of this small difference the architecture of (32, 32, 32) selected during the initial grid search was 
retained for the final neural network model.
The mean training time increases with the number of neurons, ranging from approximately 16 to 23 seconds. Increasing the number 
of neurons beyond the selected architecture therefore increases computational time without improving prediction accuracy.

### Impact of activation function on model error
The influence of the activation function on prediction accuracy was investigated using 3-fold cross validation, while keeping 
the other neural network hyperparameters constant. The results of this comparison are compiled below in Table 6.

Table 6. Average NRMSE and mean training time for different activation functions
|Activation Function|Average NRMSE|Mean Training Time (s)|
|-------------------|-------------|----------------------|
|sigmoid             |0.38257      |15.74                 |
|tanh                |0.38439      |16.29                 |
|relu                |0.38446      |15.00                 |
|leakyrelu           |0.38503      |15.48                 |

The results indicate that the choice of activation function has a relatively small influence on the overall prediction error 
for the selected architecture. Sigmoid resulted in the lowest average NRMSE, while leakyrelu resulted in the highest.
However, the difference between sigmoid and tanh was only 0.47% which is small compared to the standard deviations observed across the three folds.
Because of this, the tanh activation function selected during the initial grid search was retained for the final neural network 
model. 
The mean training times are also comparable across the four activation functions, ranging from approximately 15 to 16 seconds. 
Thus, the choice of activation function does not appear to have a considerable impact on computational time for the 
configurations investigated.

### Impact of weight decay on model error
The optimal weight decay value was found to be 0.0. This value was chosen based on comparison of the average NRMSE 
values for all target parameters across a 4-fold cross validation, while keeping the other neural network hyperparameters 
constant. The average NRMSE across the three target parameters (specific growth rate, specific death rate, and specific 
production rate) was calculated for each weight decay value, and the value corresponding to the lowest average NRMSE was 
chosen as the optimal value. The results of this comparison are compiled below in Table 7.

Table 7. Average NRMSE and mean training time for weight decay values
|Weight Decay|Average NRMSE |Mean Training Time (s) |
|------------|--------------|-----------------------|
|0           |0.38446       |16.69633               |
|0.00001     |0.38446       |16.50949               |
|0.0001      |0.38446       |16.34126               |
|0.001       |0.38442       |16.52427               |
|0.01        |0.38422       |16.40143               |

The results indicate that weight decay has a negligible influence on the overall prediction error within the investigated
range. All average NRMSE values are very similar, differing by 0.062% between the largest and smallest values. 
The same trend can be observed in Figure 4, which presents the mean NRMSE for each target parameter.

Figure 4. Mean NRMSE of target parameters with change in weight decay
![weight_decay_analysis.png](figures/weight_decay_analysis.png)

Although the NRMSE varies slightly between weight decay values, the changes are minimal for all three target parameters. 
Increasing the weight decay did not produce a meaningful improvement in prediction accuracy of the model. The average NRMSE
values obtained between weight decay values of 0.0, 0.00001 , and 0.0001 were identical, indicating that these values produce
effectively equivalent results. The average NRMSE values for weight decay values of 0.001 and 0.01 differed slightly from
those obtained for 0.0, 0.00001, and 0.0001, however this small variation may be attributed to system noise.
Because of this, a weight decay value of 0.0 was selected for the final neural network model, as this avoids introducing 
additional regularization when it does not provide a significant reduction in prediction error.

The mean training times are also comparable across the five weight decay values, ranging from approximately 16 to 17 seconds.
Thus, a difference in weight decay value does not seem to have a significant impact on computational time either.

### Impact of batch size and learning rate on model error

Figure 5.a. Mean NRMSE of target parameters with change in batch size
![lr_batch_batch_size.png](figures/lr_batch_batch_size.png)

Figure 5.b Mean NRMSE of target parameters with change in learning rate
![lr_batch_learning_rate.png](figures/lr_batch_learning_rate.png)

Five learning rates were investigated using 3-fold cross-validation, with the other hyperparameters held constant. This was done to 
determine how the size of the weight adjustments affected the network's prediction accuracy.

The available results show that a learning rate of 0.0003 produced a mean NRMSE of approximately 0.3908, while increasing the learning rate
to 0.001 reduced it to 0.3835. A learning rate of 0.003 gave a mean NRMSE of approximately 0.3830, and increasing it further to 0.006 
increased the NMRSE to 0.3843. This shows us that increasing the learning rate indefinitely does not always guarantee improvement but that 
keeping it as low as possible won’t mean we’re closer to the real value as demonstrated by the NRMSE of 0.003 being higher than the one for 
0.001. One could argue that their NRMSE are quite similar and we could err on the side of caution however as mentioned before, smaller 
steps take longer which can overload the system if the dataset becomes bigger.

Then for batch size we notice that its effect are starker when it comes to training time going from 128 to 256 decrease training time by 
approximately 6s. A batch size of 512 was chosen since it has the lowest average NRMSE  and a shorter training time although not the 
shortest which would be a batch size of 1024. 1024 would also be a reasonable choice because its NRMSE is very close to the 512 batch size 
however, once again, the added complexity doesn’t offer many benefits so the simpler hyperparameter is chosen.



## Comparison with optimized polynomial regression model
The optimized polynomial regression model was evaluated to compare the predictive performance and computational time 
with those of the neural network. Polynomial degrees from 1 to 4 were investigated using 3-fold cross validation. 
The average NRMSE across the three target parameters was calculated and compared, and the degree corresponding to the
lowest average NRMSE was selected as the optimal. The results are presented in Table 8.

Table 8. Average NRMSE and mean training time for different polynomial degrees
|Polynomial Degree|Average NRMSE|Mean Training Time (s)|
|-----------------|-------------|----------------------|
|1                |0.07251      |0.00687               |
|2                |0.05940      |0.02573               |
|3                |0.05333      |0.10450               |
|4                |0.05067      |0.29924               |

The results show that increasing the polynomial degree improves prediction accuracy, indicated by the decreasing values 
for the average NRMSE. This result is also demonstrated in Figure 5, which presents the mean NRMSE for each target parameter

Figure 6. Mean NRMSE of target parameters with change in polynomial degree
![polynomial_degree_analysis.png](figures/polynomial_degree_analysis.png)

The predictive performance of the optimized polynomial regression model was further evaluated by comparing it's predicted
values with the actual values for each target parameter, as illustrated in Figure 6.

Figure 7. Actual vs predicted values of the optimized polynomial regression model
![polynomial_actual_vs_predicted.png](figures/polynomial_actual_vs_predicted.png)

The closer the predicted values are to the diagonal line representing perfect prediction, the more accurately the model
reproduces the actual values. This provides a visual assessment of the model's ability to predict the specific growth rate,
specific death rate, and the specific production rate.

**POLYNOMIAL LOWER NRMSE THAN NEURAL MODEL**\
When comparing the optimized polynomial regression model with the optimized neural network, it can be seen that the neural
network results in a larger average NRMSE 0f 0.37377 in comparison to 0.05067 for polynomial regression, and a larger 
average training time of 20.04s, in comparison to 0.046s for the neural network and polynomial mode respectively. 
From this, it can be concluded that the optimized polynomial model outperforms the neural network in prediction accuracy 
and computational efficiency.

One explanation for this is that the relationship between the target and input variables may be adequately represented by 
polynomial functions. A 4th degree polynomial model is able to capture nonlinear relationships and interactions between
input variables without requiring the more complex architecture of the neural network. Consequently, polynomial regression
may provide a sufficiently accurate representation of the underlying relationships in the dataset.

Neural networks, in contrast, have a greater number of trainable parameters and require iterative training to adjust their
weights and biases. Although this allows modeling of complex nonlinear relationships, it also increases the computational 
requirements and amount of data needed to achieve good generalization. The neural network may not have fully captured
the relationships within the dataset, possibly due to limitations in the architecture, training duration, or hyperparameter
configuration.

**POLYNOMIAL HIGHER NRMSE THAN NEURAL MODEL**\
The optimized neural network achieved a lower average NRMSE than the polynomial regression model, indicating better overall 
prediction accuracy for the three target parameters. However, polynomial regression required substantially 
less training time. This difference can be explained by the different modeling approaches and computational requirements 
of the two methods.

The neural network's lower prediction error may be attributed to its ability to learn complex nonlinear relationships 
between the input variables and target parameters. Through multiple hidden layers and adjustable weights, the neural 
network can identify more intricate patterns and interactions within the dataset. This flexibility may allow it to 
represent relationships that cannot be captured as effectively by a 4th degree polynomial model. Additionally, the 
neural network can learn these relationships through iterative adjustments during training, potentially improving its 
ability to generalize to unseen observations.

In contrast, polynomial regression uses a predefined mathematical structure to represent relationships between the input 
and output variables. Although increasing the polynomial degree allows more complex relationships and interactions to be 
modeled, the model remains restricted to the polynomial terms generated from the input variables. Consequently, it may 
not capture all the underlying patterns in the dataset as effectively as the neural network. Despite this, polynomial 
regression still provides a relatively accurate representation of the data while maintaining a much simpler model structure,
as previously demonstrated in Figure 6 above.

**training time (should apply to either case)**\
The difference in training time is also expected due to the different approaches used by the models. While the neural network
required about 20 seconds to train, the polynomial regression model required less than 1 second. Polynomial regression 
involves transforming the input variables into polynomial features and fitting a linear regression model to these features,
which is a computationally inexpensive process compared to the repeated forward and backward passes required to train the 
neural network over multiple epochs.

### Future improvements
Due to computational time constraints, most hyperparameters were optimized individually while keeping the remaining parameters 
constant. However, the optimal value of one hyperparameter may depend on the values of others. With additional computational 
resources, different combinations of hidden-layer configurations, activation functions, learning rates and batch sizes could be 
tested simultaneously to determine whether a better overall configuration can be obtained.


## Conclusion
A fully connected neural network was developed to predict the specific growth, death and production rates of cells. Five 
hyperparameters were investigated to improve prediction accuracy while considering model complexity and computational time.
The selected neural network consists of three hidden layers with 32 neurons each, a tanh activation function, a learning rate of 
XXX, a batch size of XXX and a weight decay of 0. The results indicate that increasing model complexity does not necessarily 
improve prediction accuracy.
The optimized neural network achieved a lower average NRMSE than the optimized polynomial regression model, indicating better 
prediction accuracy. However, polynomial regression required considerably less training time. Therefore, the neural network is 
more suitable when prediction accuracy is prioritized, while polynomial regression offers greater computational efficiency.





