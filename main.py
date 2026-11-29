import os
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.classes import ModelC
from src.functions import (
    load_dataset,
    grid_search,
    run_optimization_HLayers_and_Activation,
    run_CV_Analysis_HLayers_and_Activation
    )

from src.constants import (
    DATA,
    targets,
    RANDOM_STATE,
    EPOCHS,
    LEARNING_RATE,
    BATCH_SIZE,
    WEIGHT_DECAY,
    SAMPLE_SIZE,
    HIDDEN_LAYERS,
    ACTIVATIONS
    )

# optimal_parameters = {
#     "hidden_layers": (64,),
#     "activation": "relu",
#     "learning_rate": 0.001,
#     "batch_size": 1024
# }
#
# # Load the complete dataset
# x, y = load_dataset(sample_size=1000)
#
# # Test the neural network configurations
# grid_search(x, y, epochs=600)
#
# model_c = ModelC(
#     filepath=DATA,
#     optimal_parameters=optimal_parameters,
#     random_state=42
# )
#
# # load data
# model_c.load_data(2000)
#
# # polynomial regression optimization
# print("\nOptimizing Polynomial Regression...")
#
# polynomial_results, polynomial_summary, optimal_degree = (model_c.optimize_polynomial_regression())
#
# print("\nPolynomial Regression Results:")
# print(polynomial_summary)
# print(f"\nOptimal polynomial degree: {optimal_degree}")
#
# # weight decay optimization
# print("\nOptimizing Weight Decay...")
#
# weight_decay_results, weight_decay_summary, optimal_weight_decay = (model_c.optimize_weight_decay())
#
# print("\nWeight Decay Results:")
# print(weight_decay_summary)
# print(f"\nOptimal weight decay: {optimal_weight_decay}")
#
# # final results
# print("\nModel C optimization completed!")
#
# print("\nFinal Results:")
# print(f"Optimal polynomial degree: {optimal_degree}")
# print(f"Optimal weight decay: {optimal_weight_decay}")

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Load once and use the same dataset for all three project sections.
x, y = load_dataset(file_path=DATA, sample_size=SAMPLE_SIZE)
print("Dataset loaded:", x.shape, y.shape)

# ---------------------------------------------------------------
# Optimize hidden-layer architecture and activation.
# ---------------------------------------------------------------
print("\n" + "=" * 65)
print("HIDDEN-LAYER AND ACTIVATION OPTIMIZATION")
print("=" * 65)

parameters_a = {
    "hidden_layers": HIDDEN_LAYERS[0],
    "activation": ACTIVATIONS[0],
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "weight_decay": WEIGHT_DECAY,
    "epochs": EPOCHS,
    "random_state": RANDOM_STATE,
    "verbose": False,
}
grid_a = {
    "hidden_layers": HIDDEN_LAYERS,
    "activation": ACTIVATIONS,
}

search_a, losses_a, ranking_a = run_optimization_HLayers_and_Activation(
    x, y, targets,
    grid_a, parameters_a
)
search_a.to_csv("tables/person_a_search.csv", index=False)
losses_a.to_csv("tables/person_a_losses.csv", index=False)
ranking_a.to_csv("tables/person_a_ranking.csv", index=False)

if ranking_a.empty:
    raise RuntimeError("Person A optimization returned no ranked configurations.")

best_a = ranking_a.iloc[0]
optimal_hidden_layers = best_a["hidden_layers"]

if isinstance(optimal_hidden_layers, str):
    import ast
    optimal_hidden_layers = ast.literal_eval(optimal_hidden_layers)
optimal_activation = str(best_a["activation"])

print("\nSelected parameters:")
print("Hidden layers:", optimal_hidden_layers)
print("Activation:", optimal_activation)

# keep model cross-validation comparison/analysis
cv_a, cv_summary_a = run_CV_Analysis_HLayers_and_Activation(
    x, y, targets,
    parameters_a, ACTIVATIONS
)
cv_a.to_csv("tables/person_a_cv.csv", index=False)
cv_summary_a.to_csv("tables/person_a_cv_summary.csv", index=False)

# ---------------------------------------------------------------
# Optimize learning rate and batch size using model a result.
# ---------------------------------------------------------------
print("\n" + "=" * 65)
print("LEARNING-RATE AND BATCH-SIZE OPTIMIZATION")
print("=" * 65)

base_parameters_b = {
    "hidden_layers": optimal_hidden_layers,
    "activation": optimal_activation,
    "weight_decay": 0.0,
}
ranking_b, best_model_b = grid_search(
    x, y, base_parameters=base_parameters_b, epochs=EPOCHS
)

if ranking_b.empty:
    raise RuntimeError("Person B optimization returned no ranked configurations.")

best_b = ranking_b.iloc[0]
optimal_learning_rate = float(best_b["learning_rate"])
optimal_batch_size = int(best_b["batch_size"])

print("\nSelected parameters:")
print("Learning rate:", optimal_learning_rate)
print("Batch size:", optimal_batch_size)

# Collect model a and b results directly
optimal_parameters = {
    "hidden_layers": optimal_hidden_layers,
    "activation": optimal_activation,
    "learning_rate": optimal_learning_rate,
    "batch_size": optimal_batch_size,
}

# ---------------------------------------------------------------
# Optimize polynomial degree and weight decay.
# ---------------------------------------------------------------
print("\n" + "=" * 65)
print("POLYNOMIAL REGRESSION AND WEIGHT-DECAY OPTIMIZATION")
print("=" * 65)

model_c = ModelC(
    filepath=DATA,
    optimal_parameters=optimal_parameters,
    random_state=RANDOM_STATE,
)
model_c.load_data(sample_size=SAMPLE_SIZE)

polynomial_results, polynomial_summary, optimal_degree = (
    model_c.optimize_polynomial_regression()
)
print("\nPolynomial regression summary:")
print(polynomial_summary.to_string(index=False))
print("Optimal polynomial degree:", optimal_degree)

weight_decay_results, weight_decay_summary, optimal_weight_decay = (
    model_c.optimize_weight_decay()
)
print("\nWeight-decay summary:")
print(weight_decay_summary.to_string(index=False))
print("Optimal weight decay:", optimal_weight_decay)


# print out the final parameters
print("\n" + "=" * 65)
print("Optimization Complete!")
print("Best Model Parameters:")
print("=" * 65)
print("hidden layers:", optimal_hidden_layers)
print("activation:", optimal_activation)
print("learning rate:", optimal_learning_rate)
print("batch size:", optimal_batch_size)
print("polynomial degree:", optimal_degree)
print("weight decay:", optimal_weight_decay)
