"""
from src.functions import (
    load_dataset,
    test_epochs,
    grid_search,
    optimize_learning_rate_batch_size,
    optimize_hidden_layers_activation,
    optimize_weight_decay,
    plot_weight_decay,
    optimize_polynomial_regression,
)

# Load the complete dataset
x, y = load_dataset()

# 1. Verify the choice of epochs
test_epochs(x, y)

# 2. Find the best architecture and activation
ranking, best_model = grid_search(x, y, epochs=300)

# Extract the best architecture and activation
best_params = ranking.iloc[0].to_dict()

print("\nBest architecture and activation:")
print("Hidden layers:", best_params["hidden_layers"])
print("Activation:", best_params["activation"])

# 3. Optimize learning rate and batch size using 3-fold CV
best_params = ranking.iloc[0].to_dict()

lr_batch_summary = optimize_learning_rate_batch_size(x, y, best_params, epochs=300)

# Update the optimal learning rate and batch size
best_params["learning_rate"] = float(
     lr_batch_summary[
         lr_batch_summary["Parameter"] == "learning_rate"
     ].sort_values("Mean NRMSE mean").iloc[0]["Value"]
)

best_params["batch_size"] = int(
    lr_batch_summary[
       lr_batch_summary["Parameter"] == "batch_size"
  ].sort_values("Mean NRMSE mean").iloc[0]["Value"]
)

print("\nBest learning rate and batch size:")
print(best_params)

# 4. hidden layers
optimize_hidden_layers_activation(x, y, best_params, epochs=300)

# 5. optimize weight decay
weight_decay_results, weight_decay_summary, optimal_weight_decay = (
   optimize_weight_decay(
       x=x,
       y=y,
       optimal_parameters=best_params,
       epochs=300,
       n_splits=3
  )
 )

# Add optimal weight decay to the final parameter dictionary
best_params["weight_decay"] = float(optimal_weight_decay)

print("\nFinal optimal neural network parameters:")
print(best_params)

# 6. polynomial regression
polynomial_results, polynomial_summary, optimal_degree = (
    optimize_polynomial_regression(
        x=x,
        y=y,
        polynomial_degrees=(1, 2, 3, 4),
        n_splits=3,
        random_state=0
    )
 )

print("\nOptimal polynomial degree:", optimal_degree)
print("\nPolynomial regression results:")
print(polynomial_summary)

print("\nAll calculations completed.")
"""

from src.functions import (
    load_dataset,
    test_epochs,
    grid_search,
    optimize_learning_rate_batch_size,
    optimize_hidden_layers_activation,
    optimize_weight_decay,
    plot_weight_decay,
    optimize_polynomial_regression,
    plot_polynomial_results,
    cross_validate_best_model,
)

# Architecture selected by the group
best_params = {
    "hidden_layers": (32, 32, 32),
    "activation": "tanh",
    "learning_rate": 0.001,
    "batch_size": 1024,
    "weight_decay": 0.0,
}

# Load the complete dataset
x, y = load_dataset()

"""
# 1. Verify the choice of epochs
test_epochs(x, y)

# 2. Initial comparison of architectures and activations
# Keep the group's selected model for the figures
ranking, best_model = grid_search(
    x, y, best_params, epochs=300
)

print("\nGroup-selected architecture and activation:")
print("Hidden layers:", best_params["hidden_layers"])
print("Activation:", best_params["activation"])

# 3. Optimize learning rate and batch size using 3-fold CV
lr_batch_summary = optimize_learning_rate_batch_size(
    x, y, best_params, epochs=300
)

best_params["learning_rate"] = float(
    lr_batch_summary[
        lr_batch_summary["Parameter"] == "learning_rate"
    ].sort_values("Mean NRMSE mean").iloc[0]["Value"]
)

best_params["batch_size"] = int(
    lr_batch_summary[
        lr_batch_summary["Parameter"] == "batch_size"
    ].sort_values("Mean NRMSE mean").iloc[0]["Value"]
)

print("\nSelected learning rate and batch size:")
print(best_params)

# 4. Analyze hidden layers and activation using 3-fold CV
optimize_hidden_layers_activation(
    x, y, best_params, epochs=300
)

# 5. Optimize weight decay using 3-fold CV
weight_decay_results, weight_decay_summary, optimal_weight_decay = (
    optimize_weight_decay(
        x=x,
        y=y,
        optimal_parameters=best_params,
        epochs=300,
        n_splits=3
    )
)

best_params["weight_decay"] = float(optimal_weight_decay)

print("\nFinal neural network parameters:")
print(best_params)

# 6. Evaluate the final model using 4-fold CV
cross_validate_best_model(
    x, y, best_params, epochs=300
)
"""

# 7. Polynomial regression
polynomial_results, polynomial_summary, optimal_degree = (
    optimize_polynomial_regression(
        x=x,
        y=y,
        polynomial_degrees=(1, 2, 3, 4),
        n_splits=3,
        random_state=0
    )
)

plot_polynomial_results(
    polynomial_results,
    polynomial_degrees=(1, 2, 3, 4)
)

print("\nOptimal polynomial degree:", optimal_degree)
print("\nPolynomial regression results:")
print(polynomial_summary)

print("\nAll calculations completed.")
