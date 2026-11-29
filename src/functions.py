# import os
# import random
# import numpy as np
# import pandas as pd
# import torch
# from sklearn.metrics import root_mean_squared_error
# from sklearn.model_selection import train_test_split, ParameterGrid
# from src.classes import FullyConnectedNeuralNetwork
# from src.constants import DATA, targets, features
# from matplotlib import pyplot as plt
# import time
#
# random.seed(0)
# np.random.seed(0)
# torch.manual_seed(0)
#
#
# def load_dataset(file_path=DATA, sample_size=None):
#     df = pd.read_csv(file_path)
#     if sample_size is not None:
#         df = df.sample(n=sample_size, random_state=0)
#     x = df.loc[:, features].to_numpy()
#     y = df.loc[:, targets].to_numpy()
#     return x, y
#
#
# def test_epochs(x, y):
#     os.makedirs("figures", exist_ok=True)
#
#     torch.manual_seed(0)
#
#     model = FullyConnectedNeuralNetwork(
#         hidden_layers=(16, 8),
#         activation="relu",
#         learning_rate=0.001,
#         epochs=1000,
#         batch_size=128,
#         random_state=0,
#         verbose=False
#     )
#
#     model.fit(x, y)
#
#     epochs = range(1, len(model.loss_train_history) + 1)
#
#     plt.figure(figsize=(8, 5))
#
#     plt.plot(epochs, model.loss_train_history, label="Training loss")
#     plt.plot(epochs, model.loss_valid_history, label="Validation loss")
#
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss (MSE)")
#     plt.title("Training and Validation Loss")
#     plt.legend()
#
#     plt.savefig("figures/epoch_loss.png", dpi=300)
#     plt.close()
#
#     return model
#
#
# def grid_search(x, y, epochs=600):
#     os.makedirs("tables", exist_ok=True)
#     os.makedirs("figures", exist_ok=True)
#
#     # Split the dataset
#     x_train, x_test, y_train, y_test = train_test_split(
#         x, y, test_size=0.2, random_state=0
#     )
#
#     # Hyperparameters to compare
#     param_grid = dict(
#         hidden_layers=[
#             (5,),
#             (8, 16, 32),
#             (32, 16, 8),
#             (16, 32, 64),
#             (8, 32, 16, 64),
#         ],
#         activation=["sigmoid", "tanh", "relu", "leakyrelu"],
#         learning_rate=[0.001, 0.01],
#         batch_size=[512, 1024],
#         weight_decay=[0.0, 0.001],
#     )
#
#     n_iters = len(ParameterGrid(param_grid))
#
#     records = []
#     ranking_records = []
#
#     best_score = float("inf")
#     best_model = None
#     best_predictions = None
#     best_records = []
#
#     # Calculate IQR for NRMSE
#     iqr = (
#             np.quantile(y_test, 0.75, axis=0)
#             - np.quantile(y_test, 0.25, axis=0)
#     )
#
#     if np.any(iqr == 0):
#         raise ValueError("Cannot calculate NRMSE because an IQR is zero.")
#
#         # Train and evaluate each configuration
#     for i, hyperparameters in enumerate(ParameterGrid(param_grid), start=1):
#
#         torch.manual_seed(0)
#
#         model = FullyConnectedNeuralNetwork(
#             epochs=epochs,
#             verbose=False,
#             random_state=0,
#             **hyperparameters
#         )
#
#         # Measure training time
#         start_time = time.perf_counter()
#
#         model.fit(x_train, y_train)
#
#         training_time = time.perf_counter() - start_time
#
#         # Predict the test set
#         y_pred = model.predict(x_test)
#
#         nrmse_values = []
#         current_records = []
#
#         # Calculate errors for all three targets
#         for j, target in enumerate(targets):
#             rmse = root_mean_squared_error(
#                 y_test[:, j],
#                 y_pred[:, j]
#             )
#
#             nrmse = rmse / iqr[j]
#             nrmse_values.append(nrmse)
#
#             record = dict(hyperparameters)
#             record["Target"] = target
#             record["RMSE"] = rmse
#             record["NRMSE"] = nrmse
#             record["Training Time [s]"] = training_time
#
#             records.append(record)
#             current_records.append(record)
#
#             # Average normalized error across the three targets
#         mean_nrmse = np.mean(nrmse_values)
#
#         ranking = dict(hyperparameters)
#
#         ranking["Mean NRMSE"] = mean_nrmse
#         ranking["Training Time [s]"] = training_time
#
#         for j, target in enumerate(targets):
#             ranking[f"RMSE - {target}"] = current_records[j]["RMSE"]
#             ranking[f"NRMSE - {target}"] = current_records[j]["NRMSE"]
#
#         ranking_records.append(ranking)
#
#         # Keep the best-performing model
#         if mean_nrmse < best_score:
#             best_score = mean_nrmse
#             best_model = model
#             best_predictions = y_pred.copy()
#             best_records = current_records.copy()
#
#         print(f"Completed {i}/{n_iters} configurations")
#
#         # Save the 15 best configurations completed so far
#         df_results = pd.DataFrame(ranking_records)
#
#         df_results = df_results.sort_values(
#             "Mean NRMSE"
#         ).head(15)
#
#         df_results.to_csv(
#             "tables/table_model_ranking.csv",
#             index=False
#         )
#
#         # Save ranking, best model first
#     df_ranking = pd.DataFrame(ranking_records)
#     df_ranking = df_ranking.sort_values("Mean NRMSE").head(15)
#
#     df_ranking.to_csv(
#         "tables/table_model_ranking.csv",
#         index=False
#     )
#
#     pd.DataFrame(best_records).to_csv(
#         "tables/table_best_model.csv",
#         index=False
#     )
#
#     # -----------------------------------------
#     # ACTUAL VS PREDICTED FOR THE BEST MODEL
#     # -----------------------------------------
#
#     fig, axes = plt.subplots(1, 3, figsize=(15, 4))
#
#     for j, target in enumerate(targets):
#         axes[j].scatter(
#             y_test[:, j],
#             best_predictions[:, j],
#             s=10,
#             alpha=0.5
#         )
#
#         lower = min(
#             np.min(y_test[:, j]),
#             np.min(best_predictions[:, j])
#         )
#
#         upper = max(
#             np.max(y_test[:, j]),
#             np.max(best_predictions[:, j])
#         )
#
#         # Perfect prediction reference line
#         axes[j].plot(
#             [lower, upper],
#             [lower, upper],
#             "k--"
#         )
#
#         axes[j].set_xlabel("Actual")
#         axes[j].set_ylabel("Predicted")
#         axes[j].set_title(target, fontsize=10)
#
#     fig.tight_layout()
#     fig.savefig("figures/best_model_predictions.png", dpi=300)
#     plt.close(fig)
#
#     # -----------------------------------------
#     # TRAINING AND VALIDATION LOSS
#     # -----------------------------------------
#
#     epoch_numbers = range(
#         1, len(best_model.loss_train_history) + 1
#     )
#
#     plt.figure(figsize=(8, 5))
#
#     plt.plot(
#         epoch_numbers,
#         best_model.loss_train_history,
#         label="Training loss"
#     )
#
#     plt.plot(
#         epoch_numbers,
#         best_model.loss_valid_history,
#         label="Validation loss"
#     )
#
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss (MSE)")
#     plt.title("Best Model: Training and Validation Loss")
#     plt.legend()
#
#     plt.savefig("figures/best_model_loss.png", dpi=300)
#     plt.close()
#
#     print("\nBest model:")
#     print(df_ranking.head(1).to_string(index=False))
#
#     return df_ranking, best_model

import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (
    KFold, ParameterGrid, train_test_split
)

from src.classes import FullyConnectedNeuralNetwork
from src.constants import (
    DATA, features, targets, RANDOM_STATE, EPOCHS,
    LEARNING_RATES, BATCH_SIZES
)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


def progress_bar(c_iter, n_iters, n_updates=1000, length_bar=20):
    update_every = max(1, round(n_iters / n_updates))

    if c_iter % update_every == 0:
        progress = c_iter / n_iters
        length_fill = round(length_bar * progress)
        length_void = length_bar - length_fill

        sys.stdout.write(
            f"\r{progress:6.0%} ["
            + length_fill * "="
            + length_void * " "
            + "]"
        )


def evaluate_model(model, x_test, y_test, targets):
    y_pred = model.predict(x_test)

    iqr = (
            np.quantile(y_test, 0.75, axis=0)
            - np.quantile(y_test, 0.25, axis=0)
    )

    records = []

    for j, target in enumerate(targets):
        rmse = root_mean_squared_error(
            y_test[:, j], y_pred[:, j]
        )

        nrmse = rmse / iqr[j]

        records.append({
            "target": target,
            "RMSE": rmse,
            "NRMSE": nrmse
        })

    return records


def optimize_neural_network(
        x, y, targets, param_grid, model_parameters
):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=0
    )

    records = []
    loss_records = []
    combinations = list(ParameterGrid(param_grid))

    for i, hyperparameters in enumerate(combinations, start=1):
        parameters = model_parameters.copy()
        parameters.update(hyperparameters)

        model = FullyConnectedNeuralNetwork(**parameters)
        model.fit(x_train, y_train)

        results = evaluate_model(model, x_test, y_test, targets)

        for epoch in range(model.epochs):
            loss_records.append({
                "hidden_layers": str(parameters["hidden_layers"]),
                "activation": parameters["activation"],
                "epoch": epoch + 1,
                "loss_train": model.loss_train_history[epoch],
                "loss_valid": model.loss_valid_history[epoch]
            })

        for result in results:
            result.update(hyperparameters)
            records.append(result)

        progress_bar(i, len(combinations))

    return pd.DataFrame(records), pd.DataFrame(loss_records)


def cross_validate_neural_network(
        x, y, targets, model_parameters, parameter_name, values
):
    kf = KFold(n_splits=4, shuffle=True, random_state=0)
    records = []

    for value in values:
        for fold, (train_idx, test_idx) in enumerate(
                kf.split(x), start=1
        ):
            parameters = model_parameters.copy()
            parameters[parameter_name] = value

            model = FullyConnectedNeuralNetwork(**parameters)
            model.fit(x[train_idx], y[train_idx])

            results = evaluate_model(
                model, x[test_idx], y[test_idx], targets
            )

            for result in results:
                result["parameter"] = parameter_name
                result["value"] = str(value)
                result["fold"] = fold
                records.append(result)

    return pd.DataFrame(records)


def run_optimization_HLayers_and_Activation(x, y, targets, param_grid, model_parameters):
    df_search, df_losses = optimize_neural_network(
        x,
        y,
        targets,
        param_grid,
        model_parameters
    )

    ranking = (
        df_search
        .groupby(["hidden_layers", "activation"])["NRMSE"]
        .mean()
        .sort_values()
        .reset_index()
    )

    if not ranking.empty:
        best = ranking.iloc[0]
        print("\nOPTIMAL PARAMETERS FROM PERSON A")
        print("Hidden layers:", best["hidden_layers"])
        print("Activation:", best["activation"])

    return df_search, df_losses, ranking


def run_CV_Analysis_HLayers_and_Activation(x, y, targets, model_parameters, ACTIVATIONS):
    cv_parameters = model_parameters.copy()
    cv_parameters["hidden_layers"] = (16, 32, 64, 32, 16)
    cv_parameters["activation"] = "tanh"

    # to be updated !!!!!!!!!!!!!!

    architectures = [
        (32, 32, 32),  # simple
        (16, 32, 32, 16),  # simple
        (16, 32, 64, 32, 16),  # optimal
        (16, 32, 64, 32, 16, 8),
        (32, 64, 64, 64, 32, 16)
    ]

    df_hidden = cross_validate_neural_network(
        x,
        y,
        targets,
        cv_parameters,
        "hidden_layers",
        architectures
    )

    df_activation = cross_validate_neural_network(
        x,
        y,
        targets,
        cv_parameters,
        "activation",
        ACTIVATIONS
    )

    df_cv = pd.concat(
        [df_hidden, df_activation],
        ignore_index=True
    )

    summary = (
        df_cv
        .groupby(["parameter", "value", "target"])
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_sd=("RMSE", "std"),
            NRMSE_mean=("NRMSE", "mean"),
            NRMSE_sd=("NRMSE", "std")
        )
        .reset_index()
    )

    return df_cv, summary


def load_dataset(file_path=DATA, sample_size=None):
    df = pd.read_csv(file_path)
    if sample_size is not None:
        df = df.sample(n=sample_size, random_state=0)
    x = df.loc[:, features].to_numpy()
    y = df.loc[:, targets].to_numpy()
    return x, y


def test_epochs(x, y):
    os.makedirs("figures", exist_ok=True)

    torch.manual_seed(0)

    model = FullyConnectedNeuralNetwork(
        hidden_layers=(16, 8),
        activation="relu",
        learning_rate=0.001,
        epochs=1000,
        batch_size=128,
        random_state=0,
        verbose=False
    )

    model.fit(x, y)

    epochs = range(1, len(model.loss_train_history) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(epochs, model.loss_train_history, label="Training loss")
    plt.plot(epochs, model.loss_valid_history, label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.savefig("figures/epoch_loss.png", dpi=300)
    plt.close()

    return model


# def grid_search(x, y, base_parameters, epochs=EPOCHS):
#     os.makedirs("tables", exist_ok=True)
#     os.makedirs("figures", exist_ok=True)
#
#     # Split the dataset
#     x_train, x_test, y_train, y_test = train_test_split(
#         x, y, test_size=0.2, random_state=0
#     )
#
#     # Hyperparameters to compare
#     # model a selected architecture and activation stay fixed
#     # model b optimizes only learning rate and batch size with weight decay held at 0
#     # model c performs its optimization last
#
#     param_grid = dict(
#         learning_rate=LEARNING_RATES,
#         batch_size=BATCH_SIZES,
#     )
#
#     n_iters = len(ParameterGrid(param_grid))
#
#     records = []
#     ranking_records = []
#
#     best_score = float("inf")
#     best_model = None
#     best_predictions = None
#     best_records = []
#
#     # calculate IQR for NRMSE
#     iqr = (
#             np.quantile(y_test, 0.75, axis=0)
#             - np.quantile(y_test, 0.25, axis=0)
#     )
#
#     if np.any(iqr == 0):
#         raise ValueError("Cannot calculate NRMSE because an IQR is zero.")
#
#         # Train and evaluate each configuration
#     for i, hyperparameters in enumerate(ParameterGrid(param_grid), start=1):
#
#         torch.manual_seed(0)
#
#         model_parameters = dict(base_parameters)
#         model_parameters.update(hyperparameters)
#         model_parameters.update({
#             "weight_decay": 0.0,
#             "epochs": epochs,
#             "verbose": False,
#             "random_state": 0,
#         })
#         model = FullyConnectedNeuralNetwork(**model_parameters)
#
#         # measure training time
#         start_time = time.perf_counter()
#
#         model.fit(x_train, y_train)
#
#         training_time = time.perf_counter() - start_time
#
#         # Predict the test set
#         y_pred = model.predict(x_test)
#
#         nrmse_values = []
#         current_records = []
#
#         # Calculate errors for all three targets
#         for j, target in enumerate(targets):
#             rmse = root_mean_squared_error(
#                 y_test[:, j],
#                 y_pred[:, j]
#             )
#
#             nrmse = rmse / iqr[j]
#             nrmse_values.append(nrmse)
#
#             record = dict(hyperparameters)
#             record["Target"] = target
#             record["RMSE"] = rmse
#             record["NRMSE"] = nrmse
#             record["Training Time [s]"] = training_time
#
#             records.append(record)
#             current_records.append(record)
#
#             # Average normalized error across the three targets
#         mean_nrmse = np.mean(nrmse_values)
#
#         ranking = dict(hyperparameters)
#
#         ranking["Mean NRMSE"] = mean_nrmse
#         ranking["Training Time [s]"] = training_time
#
#         for j, target in enumerate(targets):
#             ranking[f"RMSE - {target}"] = current_records[j]["RMSE"]
#             ranking[f"NRMSE - {target}"] = current_records[j]["NRMSE"]
#
#         ranking_records.append(ranking)
#
#         # Keep the best-performing model
#         if mean_nrmse < best_score:
#             best_score = mean_nrmse
#             best_model = model
#             best_predictions = y_pred.copy()
#             best_records = current_records.copy()
#
#         print(f"Completed {i}/{n_iters} configurations")
#
#         # Save the 15 best configurations completed so far
#         df_results = pd.DataFrame(ranking_records)
#
#         df_results = df_results.sort_values(
#             "Mean NRMSE"
#         ).head(15)
#
#         df_results.to_csv(
#             "tables/table_model_ranking.csv",
#             index=False
#         )
#
#         # Save ranking, best model first
#     df_ranking = pd.DataFrame(ranking_records)
#     df_ranking = df_ranking.sort_values("Mean NRMSE").head(15)
#
#     df_ranking.to_csv(
#         "tables/table_model_ranking.csv",
#         index=False
#     )
#
#     pd.DataFrame(best_records).to_csv(
#         "tables/table_best_model.csv",
#         index=False
#     )
#
#     # -----------------------------------------
#     # ACTUAL VS PREDICTED FOR THE BEST MODEL
#     # -----------------------------------------
#
#     fig, axes = plt.subplots(1, 3, figsize=(15, 4))
#
#     for j, target in enumerate(targets):
#         axes[j].scatter(
#             y_test[:, j],
#             best_predictions[:, j],
#             s=10,
#             alpha=0.5
#         )
#
#         lower = min(
#             np.min(y_test[:, j]),
#             np.min(best_predictions[:, j])
#         )
#
#         upper = max(
#             np.max(y_test[:, j]),
#             np.max(best_predictions[:, j])
#         )
#
#         # Perfect prediction reference line
#         axes[j].plot(
#             [lower, upper],
#             [lower, upper],
#             "k--"
#         )
#
#         axes[j].set_xlabel("Actual")
#         axes[j].set_ylabel("Predicted")
#         axes[j].set_title(target, fontsize=10)
#
#     fig.tight_layout()
#     fig.savefig("figures/best_model_predictions.png", dpi=300)
#     plt.close(fig)
#
#     # -----------------------------------------
#     # TRAINING AND VALIDATION LOSS
#     # -----------------------------------------
#
#     epoch_numbers = range(
#         1, len(best_model.loss_train_history) + 1
#     )
#
#     plt.figure(figsize=(8, 5))
#
#     plt.plot(
#         epoch_numbers,
#         best_model.loss_train_history,
#         label="Training loss"
#     )
#
#     plt.plot(
#         epoch_numbers,
#         best_model.loss_valid_history,
#         label="Validation loss"
#     )
#
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss (MSE)")
#     plt.title("Best Model: Training and Validation Loss")
#     plt.legend()
#
#     plt.savefig("figures/best_model_loss.png", dpi=300)
#     plt.close()
#
#     print("\nBest model:")
#     print(df_ranking.head(1).to_string(index=False))
#
#     best = df_ranking.iloc[0]
#     print("\nOPTIMAL PARAMETERS FROM PERSON B")
#     print("Hidden layers (from Person A):", base_parameters["hidden_layers"])
#     print("Activation (from Person A):", base_parameters["activation"])
#     print("Learning rate:", best["learning_rate"])
#     print("Batch size:", int(best["batch_size"]))
#
#     return df_ranking, best_model


def grid_search(x, y, base_parameters, epochs=300):
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Split the dataset
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=0
    )

    # Hyperparameters to compare
    # Hyperparameters to compare
    param_grid = dict(
        learning_rate=[0.001, 0.01],
        batch_size=[512, 1024],
    )

    n_iters = len(ParameterGrid(param_grid))

    records = []
    ranking_records = []

    best_score = float("inf")
    best_model = None
    best_predictions = None
    best_records = []

    # Calculate IQR for NRMSE
    iqr = (
            np.quantile(y_test, 0.75, axis=0)
            - np.quantile(y_test, 0.25, axis=0)
    )

    if np.any(iqr == 0):
        raise ValueError("Cannot calculate NRMSE because an IQR is zero.")

        # Train and evaluate each configuration
    for i, hyperparameters in enumerate(ParameterGrid(param_grid), start=1):

        torch.manual_seed(0)

        # Combine fixed parameters from Person A with
        # the parameters currently being tested by Person B.
        model_parameters = base_parameters.copy()
        model_parameters.update(hyperparameters)

        model = FullyConnectedNeuralNetwork(
            epochs=epochs,
            verbose=False,
            random_state=0,
            **model_parameters
        )

        # Measure training time
        start_time = time.perf_counter()

        model.fit(x_train, y_train)

        training_time = time.perf_counter() - start_time

        # Predict the test set
        y_pred = model.predict(x_test)

        nrmse_values = []
        current_records = []

        # Calculate errors for all three targets
        for j, target in enumerate(targets):
            rmse = root_mean_squared_error(
                y_test[:, j],
                y_pred[:, j]
            )

            nrmse = rmse / iqr[j]
            nrmse_values.append(nrmse)

            record = dict(model_parameters)
            record["Target"] = target
            record["RMSE"] = rmse
            record["NRMSE"] = nrmse
            record["Training Time [s]"] = training_time

            records.append(record)
            current_records.append(record)

            # Average normalized error across the three targets
        mean_nrmse = np.mean(nrmse_values)

        ranking = dict(model_parameters)

        ranking["Mean NRMSE"] = mean_nrmse
        ranking["Training Time [s]"] = training_time

        for j, target in enumerate(targets):
            ranking[f"RMSE - {target}"] = current_records[j]["RMSE"]
            ranking[f"NRMSE - {target}"] = current_records[j]["NRMSE"]

        ranking_records.append(ranking)

        # Keep the best-performing model
        if mean_nrmse < best_score:
            best_score = mean_nrmse
            best_model = model
            best_predictions = y_pred.copy()
            best_records = current_records.copy()

        print(f"Completed {i}/{n_iters} configurations")

        # Save the 15 best configurations completed so far
        df_results = pd.DataFrame(ranking_records)

        df_results = df_results.sort_values(
            "Mean NRMSE"
        ).head(15)

        df_results.to_csv(
            "tables/table_model_ranking.csv",
            index=False
        )

        # Save ranking, best model first
    df_ranking = pd.DataFrame(ranking_records)
    df_ranking = df_ranking.sort_values("Mean NRMSE").head(15)

    df_ranking.to_csv(
        "tables/table_model_ranking.csv",
        index=False
    )

    pd.DataFrame(best_records).to_csv(
        "tables/table_best_model.csv",
        index=False
    )

    # -----------------------------------------
    # ACTUAL VS PREDICTED FOR THE BEST MODEL
    # -----------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for j, target in enumerate(targets):
        axes[j].scatter(
            y_test[:, j],
            best_predictions[:, j],
            s=10,
            alpha=0.5
        )

        lower = min(
            np.min(y_test[:, j]),
            np.min(best_predictions[:, j])
        )

        upper = max(
            np.max(y_test[:, j]),
            np.max(best_predictions[:, j])
        )

        # Perfect prediction reference line
        axes[j].plot(
            [lower, upper],
            [lower, upper],
            "k--"
        )

        axes[j].set_xlabel("Actual")
        axes[j].set_ylabel("Predicted")
        axes[j].set_title(target, fontsize=10)

    fig.tight_layout()
    fig.savefig("figures/best_model_predictions.png", dpi=300)
    plt.close(fig)

    # -----------------------------------------
    # TRAINING AND VALIDATION LOSS
    # -----------------------------------------

    epoch_numbers = range(
        1, len(best_model.loss_train_history) + 1
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        epoch_numbers,
        best_model.loss_train_history,
        label="Training loss"
    )

    plt.plot(
        epoch_numbers,
        best_model.loss_valid_history,
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Best Model: Training and Validation Loss")
    plt.legend()

    plt.savefig("figures/best_model_loss.png", dpi=300)
    plt.close()

    print("\nBest model:")
    print(df_ranking.head(1).to_string(index=False))

    return df_ranking, best_model


def cross_validate_best_model(x, y, best_params, epochs=300):
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    kf = KFold(n_splits=4, shuffle=True, random_state=0)

    records = []

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for fold, (train_index, test_index) in enumerate(kf.split(x)):

        print(f"Fold {fold + 1}/4")

        x_train = x[train_index]
        x_test = x[test_index]
        y_train = y[train_index]
        y_test = y[test_index]

        torch.manual_seed(0)

        model = FullyConnectedNeuralNetwork(
            hidden_layers=best_params["hidden_layers"],
            activation=best_params["activation"],
            learning_rate=float(best_params["learning_rate"]),
            batch_size=int(best_params["batch_size"]),
            weight_decay=float(best_params["weight_decay"]),
            epochs=epochs,
            random_state=0,
            verbose=False
        )

        start_time = time.perf_counter()

        model.fit(x_train, y_train)

        training_time = time.perf_counter() - start_time

        y_pred = model.predict(x_test)

        # Calculate NRMSE for each target
        iqr = (
                np.quantile(y_test, 0.75, axis=0)
                - np.quantile(y_test, 0.25, axis=0)
        )

        for j, target in enumerate(targets):

            rmse = root_mean_squared_error(
                y_test[:, j], y_pred[:, j]
            )

            if iqr[j] == 0:
                raise ValueError(f"IQR is zero for {target}")

            nrmse = rmse / iqr[j]

            records.append({
                "Fold": fold + 1,
                "Target": target,
                "RMSE": rmse,
                "NRMSE": nrmse,
                "Training Time [s]": training_time
            })

            # Training and validation loss for this fold
        epoch_numbers = range(
            1, len(model.loss_train_history) + 1
        )

        axes[fold].plot(
            epoch_numbers,
            model.loss_train_history,
            label="Training loss"
        )

        axes[fold].plot(
            epoch_numbers,
            model.loss_valid_history,
            label="Validation loss"
        )

        axes[fold].set_title(f"Fold {fold + 1}")
        axes[fold].set_xlabel("Epoch")
        axes[fold].set_ylabel("Loss (MSE)")
        axes[fold].legend()

    fig.tight_layout()
    fig.savefig("figures/four_fold_losses.png", dpi=300)
    plt.close(fig)

    # Save individual fold results
    df_results = pd.DataFrame(records)

    df_results.to_csv(
        "tables/four_fold_results.csv",
        index=False
    )

    # Calculate mean and standard deviation for each target
    df_summary = df_results.groupby(
        "Target", as_index=False
    ).agg(
        RMSE_Mean=("RMSE", "mean"),
        RMSE_SD=("RMSE", "std"),
        NRMSE_Mean=("NRMSE", "mean"),
        NRMSE_SD=("NRMSE", "std")
    )

    df_summary.to_csv(
        "tables/four_fold_summary.csv",
        index=False
    )

    print("\n4-fold cross-validation results:")
    print(df_summary.to_string(index=False))

    return df_summary