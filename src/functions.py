# =======================================================================
# FUNCTIONS
# Define reusable helper functions in this file.
# =======================================================================
"""
def calculate_average(values):
    return sum(values) / len(values)
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, ParameterGrid
from src.classes import FullyConnectedNeuralNetwork, PolynomialRegression
from src.constants import DATA, targets, features
from matplotlib import pyplot as plt
import time
from sklearn.model_selection import train_test_split, ParameterGrid, KFold


random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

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


def grid_search(x, y, epochs=300):

    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Split the dataset
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=0
    )

    # Hyperparameters to compare
    param_grid = dict(
        hidden_layers=[
            (5,),
            (8, 16, 32),
            (32, 16, 8),
            (16, 32, 64),
            (8, 32, 16, 64),
            (16, 16),
            (32, 32),
            (64, 16),
            (64, 64),
            (16, 16, 16),
            (16, 32, 16),
            (32, 32, 32),
            (32, 64, 32),
            (64, 64, 64),
            (64, 32, 16),
            (8, 16, 32, 16),
            (16, 32, 32, 16),
            (32, 64, 64, 32),
            (64, 64, 32, 16),
            (16, 32, 64, 32, 16),
            (32, 64, 64, 32, 16),
            (64, 64, 32, 16, 8),
            (16, 32, 64, 32, 16, 8),
            (32, 64, 64, 64, 32, 16),
            (64, 64, 64, 32, 16, 8),
        ],

        activation=["sigmoid", "tanh", "relu", "leakyrelu"],
        learning_rate=[0.001],
        batch_size=[1024],
        weight_decay=[0.0],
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

        model = FullyConnectedNeuralNetwork(
            epochs=epochs,
            verbose=False,
            random_state=0,
            **hyperparameters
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

            record = dict(hyperparameters)
            record["Target"] = target
            record["RMSE"] = rmse
            record["NRMSE"] = nrmse
            record["Training Time [s]"] = training_time

            records.append(record)
            current_records.append(record)

        # Average normalized error across the three targets
        mean_nrmse = np.mean(nrmse_values)

        ranking = dict(hyperparameters)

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


def optimize_learning_rate_batch_size(x, y, best_params, epochs=300):

    os.makedirs("tables", exist_ok=True)

    param_values = {
        "learning_rate": [0.0001, 0.0003, 0.001, 0.003, 0.01],
        "batch_size":  [256, 512, 1024, 2048, 4096],
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    records = []

    for parameter, values in param_values.items():

        for value in values:

            for fold, (train_idx, test_idx) in enumerate(
                kf.split(x), start=1
            ):

                torch.manual_seed(0)

                # Keep all other hyperparameters constant
                parameters = {
                    "hidden_layers": best_params["hidden_layers"],
                    "activation": best_params["activation"],
                    "learning_rate": float(best_params["learning_rate"]),
                    "batch_size": int(best_params["batch_size"]),
                    "weight_decay": float(best_params["weight_decay"]),
                }

                # Change only the hyperparameter being tested
                parameters[parameter] = value

                model = FullyConnectedNeuralNetwork(
                    epochs=epochs,
                    random_state=0,
                    verbose=False,
                    **parameters
                )

                start_time = time.perf_counter()

                model.fit(x[train_idx], y[train_idx])

                training_time = time.perf_counter() - start_time

                y_test = y[test_idx]
                y_pred = model.predict(x[test_idx])

                rmse = root_mean_squared_error(
                    y_test, y_pred, multioutput="raw_values"
                )

                iqr = (
                    np.quantile(y_test, 0.75, axis=0)
                    - np.quantile(y_test, 0.25, axis=0)
                )

                if np.any(iqr == 0):
                    raise ValueError("Cannot calculate NRMSE: IQR is zero.")

                nrmse = rmse / iqr

                record = {
                    "Parameter": parameter,
                    "Value": value,
                    "Fold": fold,
                    "Mean NRMSE": np.mean(nrmse),
                    "Training Time [s]": training_time,
                }

                for j, name in enumerate(["Growth", "Death", "Production"]):
                    record[f"{name} RMSE"] = rmse[j]
                    record[f"{name} NRMSE"] = nrmse[j]

                records.append(record)

            print(f"Completed {parameter} = {value}")

    df_results = pd.DataFrame(records)

    df_results.to_csv(
        "tables/lr_batch_3fold_results.csv",
        index=False
    )

    # Calculate mean and standard deviation across folds
    metric_columns = [
        "Mean NRMSE",
        "Training Time [s]",
        "Growth RMSE", "Growth NRMSE",
        "Death RMSE", "Death NRMSE",
        "Production RMSE", "Production NRMSE",
    ]

    df_summary = df_results.groupby(
        ["Parameter", "Value"]
    )[metric_columns].agg(["mean", "std"])

    df_summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in df_summary.columns
    ]

    df_summary = df_summary.reset_index()

    df_summary = df_summary.sort_values(
        ["Parameter", "Mean NRMSE mean"]
    )

    df_summary.to_csv(
        "tables/lr_batch_3fold_summary.csv",
        index=False
    )

    print(df_summary.to_string(index=False))

    return df_summary


def optimize_hidden_layers_activation(x, y, best_params, epochs=300):
    os.makedirs("tables", exist_ok=True)

    optimal_architecture = tuple(best_params["hidden_layers"])

    param_values = {
        "hidden_layers": [
            tuple(max(1, n // 4) for n in optimal_architecture),
            tuple(max(1, n // 2) for n in optimal_architecture),
            optimal_architecture,
            tuple(n * 2 for n in optimal_architecture),
            tuple(n * 4 for n in optimal_architecture)
        ],
        "activation": ["sigmoid", "tanh", "relu", "leakyrelu"],
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    records = []

    for parameter, values in param_values.items():

        for value in values:

            for fold, (train_idx, test_idx) in enumerate(
                    kf.split(x), start=1
            ):

                torch.manual_seed(0)

                # Keep all other hyperparameters constant
                parameters = {
                    "hidden_layers": best_params["hidden_layers"],
                    "activation": best_params["activation"],
                    "learning_rate": float(best_params["learning_rate"]),
                    "batch_size": int(best_params["batch_size"]),
                    "weight_decay": float(best_params["weight_decay"]),
                }

                # Change only the hyperparameter being tested
                parameters[parameter] = value

                model = FullyConnectedNeuralNetwork(
                    epochs=epochs,
                    random_state=0,
                    verbose=False,
                    **parameters
                )

                start_time = time.perf_counter()

                model.fit(x[train_idx], y[train_idx])

                training_time = time.perf_counter() - start_time

                y_test = y[test_idx]
                y_pred = model.predict(x[test_idx])

                rmse = root_mean_squared_error(
                    y_test, y_pred, multioutput="raw_values"
                )

                iqr = (
                        np.quantile(y_test, 0.75, axis=0)
                        - np.quantile(y_test, 0.25, axis=0)
                )

                if np.any(iqr == 0):
                    raise ValueError("Cannot calculate NRMSE: IQR is zero.")

                nrmse = rmse / iqr

                record = {
                    "Parameter": parameter,
                    "Value": str(value),
                    "Fold": fold,
                    "Mean NRMSE": np.mean(nrmse),
                    "Training Time [s]": training_time,
                }

                for j, name in enumerate(["Growth", "Death", "Production"]):
                    record[f"{name} RMSE"] = rmse[j]
                    record[f"{name} NRMSE"] = nrmse[j]

                records.append(record)

            print(f"Completed {parameter} = {value}")

    df_results = pd.DataFrame(records)

    df_results.to_csv(
        "tables/hidden_activation_3fold_results.csv",
        index=False
    )

    # Calculate mean and standard deviation across folds
    metric_columns = [
        "Mean NRMSE",
        "Training Time [s]",
        "Growth RMSE", "Growth NRMSE",
        "Death RMSE", "Death NRMSE",
        "Production RMSE", "Production NRMSE",
    ]

    df_summary = df_results.groupby(
        ["Parameter", "Value"]
    )[metric_columns].agg(["mean", "std"])

    df_summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in df_summary.columns
    ]

    df_summary = df_summary.reset_index()

    df_summary = df_summary.sort_values(
        ["Parameter", "Mean NRMSE mean"]
    )

    df_summary.to_csv(
        "tables/hidden_activation_3fold_summary.csv",
        index=False
    )

    print(df_summary.to_string(index=False))

    return df_summary

def optimize_weight_decay(
    x,
    y,
    optimal_parameters,
    weight_decay_values = (
            0,
            0.01,
            0.001,
            0.0001,
            0.00001),
    epochs=300,
    n_splits=3,
    random_state=0
):


    # Cross-validation
    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    results = []

    # Test each weight decay value
    for weight_decay in weight_decay_values:

        print(f"\nTesting weight decay: {weight_decay}")

        for fold, (train_index, valid_index) in enumerate(
            kf.split(x), start=1
        ):

            # Separate training and validation data
            x_train = x[train_index]
            x_valid = x[valid_index]

            y_train = y[train_index]
            y_valid = y[valid_index]

            # Reproducibility
            torch.manual_seed(random_state + fold)
            np.random.seed(random_state + fold)

            # Use optimal parameters from A and B
            model = FullyConnectedNeuralNetwork(
                hidden_layers=optimal_parameters["hidden_layers"],
                activation=optimal_parameters["activation"],
                learning_rate=optimal_parameters["learning_rate"],
                batch_size=optimal_parameters["batch_size"],
                weight_decay=weight_decay,
                epochs=epochs,
                random_state=random_state + fold,
                verbose=False
            )

            # Train model and measure training time
            start_time = time.perf_counter()

            model.fit(x_train, y_train)

            training_time = time.perf_counter() - start_time

            # Predict validation data
            y_pred = model.predict(x_valid)

            # Calculate RMSE and NRMSE
            rmse = root_mean_squared_error(
                y_valid,
                y_pred,
                multioutput="raw_values"
            )

            iqr = (
                np.quantile(y_valid, 0.75, axis=0)
                - np.quantile(y_valid, 0.25, axis=0)
            )

            if np.any(iqr == 0):
                raise ValueError(
                    "Cannot calculate NRMSE because an IQR is zero."
                )

            nrmse = rmse / iqr

            # Store results
            results.append({
                "Weight Decay": weight_decay,
                "Fold": fold,
                "Growth RMSE": rmse[0],
                "Death RMSE": rmse[1],
                "Production RMSE": rmse[2],
                "Growth NRMSE": nrmse[0],
                "Death NRMSE": nrmse[1],
                "Production NRMSE": nrmse[2],
                "Training Time [s]": training_time,
                "Epochs Completed": len(model.loss_train_history)
            })

            print(
                f"Fold {fold}: "
                f"Mean NRMSE = {np.mean(nrmse):.5f}"
            )

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "tables/weight_decay_cv_results.csv",
        index=False,
        float_format="%.5f"
    )

    # Calculate mean and standard deviation
    metric_columns = [
        "Growth RMSE",
        "Death RMSE",
        "Production RMSE",
        "Growth NRMSE",
        "Death NRMSE",
        "Production NRMSE",
        "Training Time [s]",
        "Epochs Completed"
    ]

    summary = results_df.groupby("Weight Decay")[
        metric_columns
    ].agg(["mean", "std"])

    summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Average NRMSE across all three targets
    summary["Average NRMSE"] = summary[
        [
            "Growth NRMSE mean",
            "Death NRMSE mean",
            "Production NRMSE mean"
        ]
    ].mean(axis=1)

    # Select the weight decay with the lowest average NRMSE
    optimal_weight_decay = summary.loc[
        summary["Average NRMSE"].idxmin(),
        "Weight Decay"
    ]

    # Save summary
    summary.to_csv(
        "tables/weight_decay_results.csv",
        index=False,
        float_format="%.5f"
    )

    print("\nOptimal weight decay:", optimal_weight_decay)
    print(summary.to_string(index=False))

    # Generate plots
    plot_weight_decay(
        x=x,
        y=y,
        results=results_df,
        optimal_parameters=optimal_parameters,
        optimal_weight_decay=optimal_weight_decay,
        epochs=epochs,
        n_splits=n_splits,
        random_state=random_state
    )

    return results_df, summary, optimal_weight_decay

def plot_weight_decay(
    x,
    y,
    results,
    optimal_parameters,
    optimal_weight_decay,
    epochs=300,
    n_splits=3,
    random_state=0
):

    # -------------------------------------------------------
    # Plot 1: Influence of weight decay on model performance
    # -------------------------------------------------------

    summary = results.groupby("Weight Decay").agg({
        "Growth NRMSE": "mean",
        "Death NRMSE": "mean",
        "Production NRMSE": "mean"
    })

    plt.figure(figsize=(8, 6))

    plt.plot(
        summary.index,
        summary["Growth NRMSE"],
        marker="o",
        label="Growth Rate"
    )

    plt.plot(
        summary.index,
        summary["Death NRMSE"],
        marker="o",
        label="Death Rate"
    )

    plt.plot(
        summary.index,
        summary["Production NRMSE"],
        marker="o",
        label="Production Rate"
    )

    plt.xlabel("Weight Decay")
    plt.ylabel("Mean NRMSE")
    plt.title("Influence of Weight Decay on Model Performance")
    plt.xscale("symlog", linthresh=1e-6)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "figures/weight_decay_analysis.png",
        dpi=300
    )

    plt.close()

    # -------------------------------------------------------
    # Plot 2: Learning curves using optimal weight decay
    # -------------------------------------------------------

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    n_cols = 2
    n_rows = int(np.ceil(n_splits / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12, 4 * n_rows)
    )

    axes = np.array(axes).flatten()

    for fold, (train_index, valid_index) in enumerate(
        kf.split(x), start=1
    ):

        # Separate training and validation data
        x_train = x[train_index]
        x_valid = x[valid_index]

        y_train = y[train_index]
        y_valid = y[valid_index]

        # Reproducibility
        torch.manual_seed(random_state + fold)
        np.random.seed(random_state + fold)

        # Use optimal parameters from A, B, and C
        model = FullyConnectedNeuralNetwork(
            hidden_layers=optimal_parameters["hidden_layers"],
            activation=optimal_parameters["activation"],
            learning_rate=optimal_parameters["learning_rate"],
            batch_size=optimal_parameters["batch_size"],
            weight_decay=optimal_weight_decay,
            epochs=epochs,
            random_state=random_state + fold,
            verbose=False
        )

        # Train model
        model.fit(x_train, y_train)

        # Retrieve loss histories
        training_loss = model.loss_train_history
        validation_loss = model.loss_valid_history

        epoch_values = range(1, len(training_loss) + 1)

        # Plot losses
        axes[fold - 1].plot(
            epoch_values,
            training_loss,
            label="Training loss"
        )

        axes[fold - 1].plot(
            epoch_values,
            validation_loss,
            label="Validation loss"
        )

        axes[fold - 1].set_title(f"Fold {fold}")
        axes[fold - 1].set_xlabel("Epoch")
        axes[fold - 1].set_ylabel("Loss (MSE)")
        axes[fold - 1].legend()
        axes[fold - 1].grid(alpha=0.3)

    # Hide unused subplots
    for i in range(n_splits, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(
        "Learning Curves Using Optimal Neural Network Parameters"
    )

    plt.tight_layout()

    plt.savefig(
        "figures/weight_decay_learning_curves.png",
        dpi=300
    )

    plt.close()

def optimize_polynomial_regression(
    x,
    y,
    polynomial_degrees=(1, 2, 3, 4),
    n_splits=3,
    random_state=0
):

    print("\nOptimizing polynomial regression...")

    # Cross-validation
    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    results = []

    # Test each polynomial degree
    for degree in polynomial_degrees:

        print(f"\nTesting degree: {degree}")

        for fold, (train_index, valid_index) in enumerate(
            kf.split(x), start=1
        ):

            # Separate training and validation data
            x_train = x[train_index]
            x_valid = x[valid_index]

            y_train = y[train_index]
            y_valid = y[valid_index]

            # Initialize polynomial regression model
            model = PolynomialRegression(degree)

            # Train model and measure training time
            start_time = time.perf_counter()

            model.fit(x_train, y_train)

            training_time = time.perf_counter() - start_time

            # Predict validation data
            y_pred = model.predict(x_valid)

            # Calculate RMSE
            rmse = root_mean_squared_error(
                y_valid,
                y_pred,
                multioutput="raw_values"
            )

            # Normalize using training target range
            target_range = (
                np.max(y_train, axis=0)
                - np.min(y_train, axis=0)
            )

            target_range = np.where(
                target_range == 0,
                1,
                target_range
            )

            nrmse = rmse / target_range

            # Store results
            results.append({
                "Degree": degree,
                "Fold": fold,
                "Growth RMSE": rmse[0],
                "Death RMSE": rmse[1],
                "Production RMSE": rmse[2],
                "Growth NRMSE": nrmse[0],
                "Death NRMSE": nrmse[1],
                "Production NRMSE": nrmse[2],
                "Training Time [s]": training_time
            })

            print(
                f"Fold {fold}: "
                f"Mean NRMSE = {np.mean(nrmse):.5f}"
            )

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "tables/polynomial_cv_results.csv",
        index=False,
        float_format="%.5f"
    )

    # Calculate mean and standard deviation
    metric_columns = [
        "Growth RMSE",
        "Death RMSE",
        "Production RMSE",
        "Growth NRMSE",
        "Death NRMSE",
        "Production NRMSE",
        "Training Time [s]"
    ]

    summary = results_df.groupby("Degree")[
        metric_columns
    ].agg(["mean", "std"])

    summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Calculate average NRMSE across all targets
    summary["Average NRMSE"] = summary[
        [
            "Growth NRMSE mean",
            "Death NRMSE mean",
            "Production NRMSE mean"
        ]
    ].mean(axis=1)

    # Select degree with lowest average NRMSE
    optimal_degree = summary.loc[
        summary["Average NRMSE"].idxmin(),
        "Degree"
    ]

    summary.to_csv(
        "tables/polynomial_results.csv",
        index=False,
        float_format="%.5f"
    )

    print("\nOptimal polynomial degree:", optimal_degree)
    print(summary.to_string(index=False))

    # Generate polynomial regression plot
    plot_polynomial_results(
        results_df,
        polynomial_degrees
    )

    return results_df, summary, optimal_degree

def plot_polynomial_results(results, polynomial_degrees):

    summary = results.groupby("Degree").agg({
        "Growth NRMSE": "mean",
        "Death NRMSE": "mean",
        "Production NRMSE": "mean"
    })

    plt.figure(figsize=(8, 6))

    plt.plot(
        summary.index,
        summary["Growth NRMSE"],
        marker="o",
        label="Growth Rate"
    )

    plt.plot(
        summary.index,
        summary["Death NRMSE"],
        marker="o",
        label="Death Rate"
    )

    plt.plot(
        summary.index,
        summary["Production NRMSE"],
        marker="o",
        label="Production Rate"
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Mean NRMSE")
    plt.title("Polynomial Regression Performance")

    plt.xticks(polynomial_degrees)

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "figures/polynomial_degree_analysis.png",
        dpi=300
    )

    plt.close()
"""

def calculate_average(values):
    return sum(values) / len(values)
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, ParameterGrid
from src.classes import FullyConnectedNeuralNetwork, PolynomialRegression
from src.constants import DATA, targets, features
from matplotlib import pyplot as plt
import time
from sklearn.model_selection import train_test_split, ParameterGrid, KFold


random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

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
        hidden_layers=(32, 32, 32),
        activation="tanh",
        learning_rate=0.001,
        epochs=1000,
        batch_size=1024,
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

def grid_search(x, y, selected_params, epochs=300):

    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Split the dataset
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=0
    )

    # Hyperparameters to compare
    param_grid = dict(
        hidden_layers=[
            (5,),
            (8, 16, 32),
            (32, 16, 8),
            (16, 32, 64),
            (8, 32, 16, 64),
            (16, 16),
            (32, 32),
            (64, 16),
            (64, 64),
            (16, 16, 16),
            (16, 32, 16),
            (32, 32, 32),
            (32, 64, 32),
            (64, 64, 64),
            (64, 32, 16),
            (8, 16, 32, 16),
            (16, 32, 32, 16),
            (32, 64, 64, 32),
            (64, 64, 32, 16),
            (16, 32, 64, 32, 16),
            (32, 64, 64, 32, 16),
            (64, 64, 32, 16, 8),
            (16, 32, 64, 32, 16, 8),
            (32, 64, 64, 64, 32, 16),
            (64, 64, 64, 32, 16, 8),
        ],

        activation=["sigmoid", "tanh", "relu", "leakyrelu"],
        learning_rate=[0.001],
        batch_size=[1024],
        weight_decay=[0.0],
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

        model = FullyConnectedNeuralNetwork(
            epochs=epochs,
            verbose=False,
            random_state=0,
            **hyperparameters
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

            record = dict(hyperparameters)
            record["Target"] = target
            record["RMSE"] = rmse
            record["NRMSE"] = nrmse
            record["Training Time [s]"] = training_time

            records.append(record)
            current_records.append(record)

        # Average normalized error across the three targets
        mean_nrmse = np.mean(nrmse_values)

        ranking = dict(hyperparameters)

        ranking["Mean NRMSE"] = mean_nrmse
        ranking["Training Time [s]"] = training_time

        for j, target in enumerate(targets):
            ranking[f"RMSE - {target}"] = current_records[j]["RMSE"]
            ranking[f"NRMSE - {target}"] = current_records[j]["NRMSE"]

        ranking_records.append(ranking)

        # Keep the best-performing model
        # Keep the model selected by the group for the figures
        if all(
                hyperparameters[key] == selected_params[key]
                for key in (
                        "hidden_layers",
                        "activation",
                        "learning_rate",
                        "batch_size",
                        "weight_decay"
                )
        ):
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
    if best_model is None:
        raise ValueError(
            "The group-selected model was not found in the grid search."
        )

    print("\nSelected model verified:")
    print("Hidden layers:", best_model.hidden_layers)
    print("Activation:", best_model.activation)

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

    print("\nGroup-selected model:")
    print(pd.DataFrame(best_records).to_string(index=False))

    return df_ranking, best_model

def cross_validate_best_model(x, y, best_params, epochs=300):

    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    kf = KFold(n_splits=4, shuffle=True, random_state=0)

    records = []
    all_actual = []
    all_predicted = []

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
        all_actual.append(y_test)
        all_predicted.append(y_pred)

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

    # Actual versus predicted for the final optimized model
    actual = np.concatenate(all_actual, axis=0)
    predicted = np.concatenate(all_predicted, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for j, target in enumerate(targets):
        axes[j].scatter(
            actual[:, j],
            predicted[:, j],
            s=10,
            alpha=0.5
        )

        lower = min(
            np.min(actual[:, j]),
            np.min(predicted[:, j])
        )

        upper = max(
            np.max(actual[:, j]),
            np.max(predicted[:, j])
        )

        axes[j].plot(
            [lower, upper],
            [lower, upper],
            "k--"
        )

        axes[j].set_xlabel("Actual")
        axes[j].set_ylabel("Predicted")
        axes[j].set_title(target, fontsize=10)

    fig.tight_layout()

    fig.savefig(
        "figures/final_model_predictions.png",
        dpi=300
    )

    plt.close(fig)

    return df_summary


def optimize_learning_rate_batch_size(x, y, best_params, epochs=300):

    os.makedirs("tables", exist_ok=True)

    param_values = {
        "learning_rate": [0.0001, 0.0003, 0.001, 0.003, 0.01],
        "batch_size":  [256, 512, 1024, 2048, 4096],
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    records = []

    for parameter, values in param_values.items():

        for value in values:

            for fold, (train_idx, test_idx) in enumerate(
                kf.split(x), start=1
            ):

                torch.manual_seed(0)

                # Keep all other hyperparameters constant
                parameters = {
                    "hidden_layers": best_params["hidden_layers"],
                    "activation": best_params["activation"],
                    "learning_rate": float(best_params["learning_rate"]),
                    "batch_size": int(best_params["batch_size"]),
                    "weight_decay": float(best_params["weight_decay"]),
                }

                # Change only the hyperparameter being tested
                parameters[parameter] = value

                model = FullyConnectedNeuralNetwork(
                    epochs=epochs,
                    random_state=0,
                    verbose=False,
                    **parameters
                )

                start_time = time.perf_counter()

                model.fit(x[train_idx], y[train_idx])

                training_time = time.perf_counter() - start_time

                y_test = y[test_idx]
                y_pred = model.predict(x[test_idx])

                rmse = root_mean_squared_error(
                    y_test, y_pred, multioutput="raw_values"
                )

                iqr = (
                    np.quantile(y_test, 0.75, axis=0)
                    - np.quantile(y_test, 0.25, axis=0)
                )

                if np.any(iqr == 0):
                    raise ValueError("Cannot calculate NRMSE: IQR is zero.")

                nrmse = rmse / iqr

                record = {
                    "Parameter": parameter,
                    "Value": value,
                    "Fold": fold,
                    "Mean NRMSE": np.mean(nrmse),
                    "Training Time [s]": training_time,
                }

                for j, name in enumerate(["Growth", "Death", "Production"]):
                    record[f"{name} RMSE"] = rmse[j]
                    record[f"{name} NRMSE"] = nrmse[j]

                records.append(record)

            print(f"Completed {parameter} = {value}")

    df_results = pd.DataFrame(records)

    df_results.to_csv(
        "tables/lr_batch_3fold_results.csv",
        index=False
    )

    # Calculate mean and standard deviation across folds
    metric_columns = [
        "Mean NRMSE",
        "Training Time [s]",
        "Growth RMSE", "Growth NRMSE",
        "Death RMSE", "Death NRMSE",
        "Production RMSE", "Production NRMSE",
    ]

    df_summary = df_results.groupby(
        ["Parameter", "Value"]
    )[metric_columns].agg(["mean", "std"])

    df_summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in df_summary.columns
    ]

    df_summary = df_summary.reset_index()

    df_summary = df_summary.sort_values(
        ["Parameter", "Mean NRMSE mean"]
    )

    df_summary.to_csv(
        "tables/lr_batch_3fold_summary.csv",
        index=False
    )

    print(df_summary.to_string(index=False))
    plot_cv_results(df_results, "lr_batch")

    return df_summary


def optimize_hidden_layers_activation(x, y, best_params, epochs=300):
    os.makedirs("tables", exist_ok=True)

    optimal_architecture = tuple(best_params["hidden_layers"])

    param_values = {
        "hidden_layers": [
            tuple(max(1, n // 4) for n in optimal_architecture),
            tuple(max(1, n // 2) for n in optimal_architecture),
            optimal_architecture,
            tuple(n * 2 for n in optimal_architecture),
            tuple(n * 4 for n in optimal_architecture)
        ],
        "activation": ["sigmoid", "tanh", "relu", "leakyrelu"],
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    records = []

    for parameter, values in param_values.items():

        for value in values:

            for fold, (train_idx, test_idx) in enumerate(
                    kf.split(x), start=1
            ):

                torch.manual_seed(0)

                # Keep all other hyperparameters constant
                parameters = {
                    "hidden_layers": best_params["hidden_layers"],
                    "activation": best_params["activation"],
                    "learning_rate": float(best_params["learning_rate"]),
                    "batch_size": int(best_params["batch_size"]),
                    "weight_decay": float(best_params["weight_decay"]),
                }

                # Change only the hyperparameter being tested
                parameters[parameter] = value

                model = FullyConnectedNeuralNetwork(
                    epochs=epochs,
                    random_state=0,
                    verbose=False,
                    **parameters
                )

                start_time = time.perf_counter()

                model.fit(x[train_idx], y[train_idx])

                training_time = time.perf_counter() - start_time

                y_test = y[test_idx]
                y_pred = model.predict(x[test_idx])

                rmse = root_mean_squared_error(
                    y_test, y_pred, multioutput="raw_values"
                )

                iqr = (
                        np.quantile(y_test, 0.75, axis=0)
                        - np.quantile(y_test, 0.25, axis=0)
                )

                if np.any(iqr == 0):
                    raise ValueError("Cannot calculate NRMSE: IQR is zero.")

                nrmse = rmse / iqr

                record = {
                    "Parameter": parameter,
                    "Value": str(value),
                    "Fold": fold,
                    "Mean NRMSE": np.mean(nrmse),
                    "Training Time [s]": training_time,
                }

                for j, name in enumerate(["Growth", "Death", "Production"]):
                    record[f"{name} RMSE"] = rmse[j]
                    record[f"{name} NRMSE"] = nrmse[j]

                records.append(record)

            print(f"Completed {parameter} = {value}")

    df_results = pd.DataFrame(records)

    df_results.to_csv(
        "tables/hidden_activation_3fold_results.csv",
        index=False
    )

    # Calculate mean and standard deviation across folds
    metric_columns = [
        "Mean NRMSE",
        "Training Time [s]",
        "Growth RMSE", "Growth NRMSE",
        "Death RMSE", "Death NRMSE",
        "Production RMSE", "Production NRMSE",
    ]

    df_summary = df_results.groupby(
        ["Parameter", "Value"]
    )[metric_columns].agg(["mean", "std"])

    df_summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in df_summary.columns
    ]

    df_summary = df_summary.reset_index()

    df_summary = df_summary.sort_values(
        ["Parameter", "Mean NRMSE mean"]
    )

    df_summary.to_csv(
        "tables/hidden_activation_3fold_summary.csv",
        index=False
    )

    print(df_summary.to_string(index=False))

    return df_summary

def optimize_weight_decay(
    x,
    y,
    optimal_parameters,
    weight_decay_values = (0, 0.01, 0.001, 0.0001, 0.00001),
    epochs=300,
    n_splits=3,
    random_state=0
):


    # Cross-validation
    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    results = []

    # Test each weight decay value
    for weight_decay in weight_decay_values:

        print(f"\nTesting weight decay: {weight_decay}")

        for fold, (train_index, valid_index) in enumerate(
            kf.split(x), start=1
        ):

            # Separate training and validation data
            x_train = x[train_index]
            x_valid = x[valid_index]

            y_train = y[train_index]
            y_valid = y[valid_index]

            # Reproducibility
            torch.manual_seed(random_state + fold)
            np.random.seed(random_state + fold)

            # Use optimal parameters from A and B
            model = FullyConnectedNeuralNetwork(
                hidden_layers=optimal_parameters["hidden_layers"],
                activation=optimal_parameters["activation"],
                learning_rate=optimal_parameters["learning_rate"],
                batch_size=optimal_parameters["batch_size"],
                weight_decay=weight_decay,
                epochs=epochs,
                random_state=random_state + fold,
                verbose=False
            )

            # Train model and measure training time
            start_time = time.perf_counter()

            model.fit(x_train, y_train)

            training_time = time.perf_counter() - start_time

            # Predict validation data
            y_pred = model.predict(x_valid)

            # Calculate RMSE and NRMSE
            rmse = root_mean_squared_error(
                y_valid,
                y_pred,
                multioutput="raw_values"
            )

            iqr = (
                np.quantile(y_valid, 0.75, axis=0)
                - np.quantile(y_valid, 0.25, axis=0)
            )

            if np.any(iqr == 0):
                raise ValueError(
                    "Cannot calculate NRMSE because an IQR is zero."
                )

            nrmse = rmse / iqr

            # Store results
            results.append({
                "Weight Decay": weight_decay,
                "Fold": fold,
                "Growth RMSE": rmse[0],
                "Death RMSE": rmse[1],
                "Production RMSE": rmse[2],
                "Growth NRMSE": nrmse[0],
                "Death NRMSE": nrmse[1],
                "Production NRMSE": nrmse[2],
                "Training Time [s]": training_time,
                "Epochs Completed": len(model.loss_train_history)
            })

            print(
                f"Fold {fold}: "
                f"Mean NRMSE = {np.mean(nrmse):.5f}"
            )

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "tables/weight_decay_cv_results.csv",
        index=False,
        float_format="%.5f"
    )

    # Calculate mean and standard deviation
    metric_columns = [
        "Growth RMSE",
        "Death RMSE",
        "Production RMSE",
        "Growth NRMSE",
        "Death NRMSE",
        "Production NRMSE",
        "Training Time [s]",
        "Epochs Completed"
    ]

    summary = results_df.groupby("Weight Decay")[
        metric_columns
    ].agg(["mean", "std"])

    summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Average NRMSE across all three targets
    summary["Average NRMSE"] = summary[
        [
            "Growth NRMSE mean",
            "Death NRMSE mean",
            "Production NRMSE mean"
        ]
    ].mean(axis=1)

    # Select the weight decay with the lowest average NRMSE
    optimal_weight_decay = summary.loc[
        summary["Average NRMSE"].idxmin(),
        "Weight Decay"
    ]

    # Save summary
    summary.to_csv(
        "tables/weight_decay_results.csv",
        index=False,
        float_format="%.5f"
    )

    print("\nOptimal weight decay:", optimal_weight_decay)
    print(summary.to_string(index=False))

    # Generate plots
    plot_weight_decay(
        x=x,
        y=y,
        results=results_df,
        optimal_parameters=optimal_parameters,
        optimal_weight_decay=optimal_weight_decay,
        epochs=epochs,
        n_splits=n_splits,
        random_state=random_state
    )

    return results_df, summary, optimal_weight_decay

def plot_weight_decay(
    x,
    y,
    results,
    optimal_parameters,
    optimal_weight_decay,
    epochs=300,
    n_splits=3,
    random_state=0
):

    # -------------------------------------------------------
    # Plot 1: Influence of weight decay on model performance
    # -------------------------------------------------------

    summary = results.groupby("Weight Decay").agg({
        "Growth NRMSE": "mean",
        "Death NRMSE": "mean",
        "Production NRMSE": "mean"
    })

    plt.figure(figsize=(8, 6))

    plt.plot(
        summary.index,
        summary["Growth NRMSE"],
        marker="o",
        label="Growth Rate"
    )

    plt.plot(
        summary.index,
        summary["Death NRMSE"],
        marker="o",
        label="Death Rate"
    )

    plt.plot(
        summary.index,
        summary["Production NRMSE"],
        marker="o",
        label="Production Rate"
    )

    plt.xlabel("Weight Decay")
    plt.ylabel("Mean NRMSE")
    plt.title("Influence of Weight Decay on Model Performance")
    plt.xscale("symlog", linthresh=1e-6)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "figures/weight_decay_analysis.png",
        dpi=300
    )

    plt.close()

    # -------------------------------------------------------
    # Plot 2: Learning curves using optimal weight decay
    # -------------------------------------------------------

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    n_cols = 2
    n_rows = int(np.ceil(n_splits / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(12, 4 * n_rows)
    )

    axes = np.array(axes).flatten()

    for fold, (train_index, valid_index) in enumerate(
        kf.split(x), start=1
    ):

        # Separate training and validation data
        x_train = x[train_index]
        x_valid = x[valid_index]

        y_train = y[train_index]
        y_valid = y[valid_index]

        # Reproducibility
        torch.manual_seed(random_state + fold)
        np.random.seed(random_state + fold)

        # Use optimal parameters from A, B, and C
        model = FullyConnectedNeuralNetwork(
            hidden_layers=optimal_parameters["hidden_layers"],
            activation=optimal_parameters["activation"],
            learning_rate=optimal_parameters["learning_rate"],
            batch_size=optimal_parameters["batch_size"],
            weight_decay=optimal_weight_decay,
            epochs=epochs,
            random_state=random_state + fold,
            verbose=False
        )

        # Train model
        model.fit(x_train, y_train)

        # Retrieve loss histories
        training_loss = model.loss_train_history
        validation_loss = model.loss_valid_history

        epoch_values = range(1, len(training_loss) + 1)

        # Plot losses
        axes[fold - 1].plot(
            epoch_values,
            training_loss,
            label="Training loss"
        )

        axes[fold - 1].plot(
            epoch_values,
            validation_loss,
            label="Validation loss"
        )

        axes[fold - 1].set_title(f"Fold {fold}")
        axes[fold - 1].set_xlabel("Epoch")
        axes[fold - 1].set_ylabel("Loss (MSE)")
        axes[fold - 1].legend()
        axes[fold - 1].grid(alpha=0.3)

    # Hide unused subplots
    for i in range(n_splits, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(
        "Learning Curves Using Optimal Neural Network Parameters"
    )

    plt.tight_layout()

    plt.savefig(
        "figures/weight_decay_learning_curves.png",
        dpi=300
    )

    plt.close()

def optimize_polynomial_regression(
    x,
    y,
    polynomial_degrees=(1, 2, 3, 4),
    n_splits=3,
    random_state=0
):

    print("\nOptimizing polynomial regression...")

    # Cross-validation
    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    results = []

    # Test each polynomial degree
    for degree in polynomial_degrees:

        print(f"\nTesting degree: {degree}")

        for fold, (train_index, valid_index) in enumerate(
            kf.split(x), start=1
        ):

            # Separate training and validation data
            x_train = x[train_index]
            x_valid = x[valid_index]

            y_train = y[train_index]
            y_valid = y[valid_index]

            # Initialize polynomial regression model
            model = PolynomialRegression(degree)

            # Train model and measure training time
            start_time = time.perf_counter()

            model.fit(x_train, y_train)

            training_time = time.perf_counter() - start_time

            # Predict validation data
            y_pred = model.predict(x_valid)

            # Calculate RMSE
            rmse = root_mean_squared_error(
                y_valid,
                y_pred,
                multioutput="raw_values"
            )

            # Normalize using training target range
            target_range = (
                np.max(y_train, axis=0)
                - np.min(y_train, axis=0)
            )

            target_range = np.where(
                target_range == 0,
                1,
                target_range
            )

            nrmse = rmse / target_range

            # Store results
            results.append({
                "Degree": degree,
                "Fold": fold,
                "Growth RMSE": rmse[0],
                "Death RMSE": rmse[1],
                "Production RMSE": rmse[2],
                "Growth NRMSE": nrmse[0],
                "Death NRMSE": nrmse[1],
                "Production NRMSE": nrmse[2],
                "Training Time [s]": training_time
            })

            print(
                f"Fold {fold}: "
                f"Mean NRMSE = {np.mean(nrmse):.5f}"
            )

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "tables/polynomial_cv_results.csv",
        index=False,
        float_format="%.5f"
    )

    # Calculate mean and standard deviation
    metric_columns = [
        "Growth RMSE",
        "Death RMSE",
        "Production RMSE",
        "Growth NRMSE",
        "Death NRMSE",
        "Production NRMSE",
        "Training Time [s]"
    ]

    summary = results_df.groupby("Degree")[
        metric_columns
    ].agg(["mean", "std"])

    summary.columns = [
        f"{metric} {statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Calculate average NRMSE across all targets
    summary["Average NRMSE"] = summary[
        [
            "Growth NRMSE mean",
            "Death NRMSE mean",
            "Production NRMSE mean"
        ]
    ].mean(axis=1)

    # Select degree with lowest average NRMSE
    optimal_degree = summary.loc[
        summary["Average NRMSE"].idxmin(),
        "Degree"
    ]

    summary.to_csv(
        "tables/polynomial_results.csv",
        index=False,
        float_format="%.5f"
    )

    print("\nOptimal polynomial degree:", optimal_degree)
    print(summary.to_string(index=False))

    # Generate polynomial regression plot
    plot_polynomial_results(
        results_df,
        polynomial_degrees
    )

    return results_df, summary, optimal_degree

def plot_polynomial_results(results, polynomial_degrees):

    summary = results.groupby("Degree").agg({
        "Growth NRMSE": "mean",
        "Death NRMSE": "mean",
        "Production NRMSE": "mean"
    })

    plt.figure(figsize=(8, 6))

    plt.plot(
        summary.index,
        summary["Growth NRMSE"],
        marker="o",
        label="Growth Rate"
    )

    plt.plot(
        summary.index,
        summary["Death NRMSE"],
        marker="o",
        label="Death Rate"
    )

    plt.plot(
        summary.index,
        summary["Production NRMSE"],
        marker="o",
        label="Production Rate"
    )

    plt.xlabel("Polynomial Degree")
    plt.ylabel("Mean NRMSE")
    plt.title("Polynomial Regression Performance")

    plt.xticks(polynomial_degrees)

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "figures/polynomial_degree_analysis.png",
        dpi=300
    )

    plt.close()
def plot_cv_results(df_results, prefix):

    os.makedirs("figures", exist_ok=True)

    for parameter in df_results["Parameter"].unique():

        subset = df_results[
            df_results["Parameter"] == parameter
        ]

        values = subset["Value"].drop_duplicates().tolist()

        errors = [
            subset.loc[
                subset["Value"] == v, "Mean NRMSE"
            ].mean()
            for v in values
        ]

        errors_sd = [
            subset.loc[
                subset["Value"] == v, "Mean NRMSE"
            ].std()
            for v in values
        ]

        times = [
            subset.loc[
                subset["Value"] == v, "Training Time [s]"
            ].mean()
            for v in values
        ]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        positions = range(len(values))

        axes[0].errorbar(
            positions,
            errors,
            yerr=errors_sd,
            marker="o",
            capsize=4
        )

        axes[0].set_ylabel("Mean NRMSE")
        axes[0].set_title("Prediction error")

        axes[1].plot(
            positions,
            times,
            marker="o"
        )

        axes[1].set_ylabel("Average training time [s]")
        axes[1].set_title("Training time")

        for ax in axes:
            ax.set_xticks(list(positions))
            ax.set_xticklabels(
                [str(v) for v in values],
                rotation=25,
                ha="right"
            )
            ax.set_xlabel(parameter.replace("_", " ").title())
            ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            f"figures/{prefix}_{parameter}.png",
            dpi=300
        )

        plt.close(fig)