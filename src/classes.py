from copy import deepcopy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import (PolynomialFeatures,StandardScaler)

from src.constants import DATA, features, targets, EPOCHS

class FullyConnectedNeuralNetwork:
    """
    Fully connected neural network for multi-output regression.

    This class provides a lightweight wrapper around a PyTorch model and
    follows a workflow similar to scikit-learn estimators:

        model = FullyConnectedNeuralNetwork(...)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

    Parameters
    ----------
    hidden_layers : tuple[int], default=(64,)
        Number of neurons in each hidden layer.

    activation : {"relu", "leakyrelu", "tanh", "sigmoid"}, default="relu"
        Activation function used after each hidden layer.

    learning_rate : float, default=0.001
        Learning rate for the AdamW optimizer.

    epochs : int, default=1000
        Number of passes through the training dataset.

    batch_size : int, default=1024
        Mini-batch size used during training.

    weight_decay : float, default=0.0
        L2 regularization coefficient used by AdamW.

    shuffle : bool, default=True
        Whether to shuffle the training data before each epoch.

    valid_frac : float, default=0.1
        Fraction of data reserved for validation.

    random_state : int or None, default=None
        Random seed used in the train-validation split.

    verbose : bool, default=False
        If True, displays training and validation losses each epoch.
    """

    def __init__(self, hidden_layers=(64,), activation="relu", learning_rate=0.001, epochs=300, batch_size=1024,
                 weight_decay=0.0, shuffle=True, valid_frac=0.1, random_state=None, verbose=False):

        self.hidden_layers = hidden_layers
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.shuffle = shuffle
        self.valid_frac = valid_frac
        self.random_state = random_state
        self.verbose = verbose
        self.loss_train_history = []
        self.loss_valid_history = []

        # Objects initialized later during training.
        self.model = None
        self.loss_fn = None
        self.optimizer = None
        self.scaler_x = None
        self.scaler_y = None

    def fit(self, x, y):
        """
        Train the neural network.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_features)
            Input features.

        y : ndarray of shape (n_samples, n_targets)
            Target values.

        Returns
        -------
        FullyConnectedNeuralNetwork
            Fitted estimator.
        """

        n_features = x.shape[1]
        n_targets = y.shape[1]

        # Step 1: Split data into training and validation sets
        x_train, x_valid, y_train, y_valid = train_test_split(x, y, test_size=self.valid_frac,
                                                              random_state=self.random_state)

        # Step 2: Standardize inputs and outputs separately
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

        self.scaler_x.fit(x_train)
        self.scaler_y.fit(y_train)

        x_train = self.scaler_x.transform(x_train)
        y_train = self.scaler_y.transform(y_train)
        x_valid = self.scaler_x.transform(x_valid)
        y_valid = self.scaler_y.transform(y_valid)

        # Step 3: Convert NumPy arrays to PyTorch tensors
        x_train = torch.tensor(x_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.float32)
        x_valid = torch.tensor(x_valid, dtype=torch.float32)
        y_valid = torch.tensor(y_valid, dtype=torch.float32)

        # Step 4: Create a dataloader for training data to simplify batch iteration
        dataset_train = TensorDataset(x_train, y_train)
        dataloader_train = DataLoader(dataset_train, batch_size=self.batch_size, shuffle=self.shuffle)

        # Step 5: Build the neural network
        self.build_model(n_features, n_targets)

        best_loss_valid = None
        best_model_state = None
        self.loss_train_history = []
        self.loss_valid_history = []

        # Step 6: Train for the specified number of epochs
        for epoch in range(1, self.epochs + 1):
            loss_train = self.train_iteration(dataloader_train)
            loss_valid = self.valid_iteration(x_valid, y_valid)
            self.loss_train_history.append(loss_train)
            self.loss_valid_history.append(loss_valid)

            # Save the model weights whenever validation loss improves
            if (best_loss_valid is None) or (loss_valid < best_loss_valid):
                best_loss_valid = loss_valid
                best_model_state = deepcopy(self.model.state_dict())

            if self.verbose:
                print(f"Epoch: {epoch:5d} | Loss (Train): {loss_train:10.3f} | Loss (Valid): {loss_valid:10.3f}")

                # Step 7: Recreate the model and restore the weights associated with the lowest validation loss
        self.build_model(n_features, n_targets)
        self.model.load_state_dict(best_model_state)

        return self

    def predict(self, x):
        """
        Generate predictions for new input samples.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        ndarray of shape (n_samples, n_targets)
            Predicted target values in the original target scale.
        """

        # Standardize the raw input data
        x = self.scaler_x.transform(x)

        # Convert the NumPy array to a PyTorch tensor
        x = torch.tensor(x, dtype=torch.float32)

        # Switch the model to evaluation mode
        self.model.eval()

        # Disable gradient tracking during prediction
        with torch.no_grad():
            y_pred = self.model(x)

            # Convert the PyTorch tensor to a NumPy array
        y_pred = y_pred.numpy(force=True)

        # Convert the standardized predictions back to the original target scale
        y_pred = self.scaler_y.inverse_transform(y_pred)

        return y_pred

    def build_model(self, n_features, n_targets):
        """
        Build the neural network architecture and optimizer.

        Parameters
        ----------
        n_features : int
            Number of input features.

        n_targets : int
            Number of output targets.
        """

        # Define the activation function
        valid_activations = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU, "leakyrelu": nn.LeakyReLU}
        nn_Activation = valid_activations[self.activation]

        seq_stack = []
        n_nodes_in = n_features

        # Add hidden layers with activation function
        for n_nodes_out in self.hidden_layers:
            seq_stack.append(nn.Linear(n_nodes_in, n_nodes_out))
            seq_stack.append(nn_Activation())

            n_nodes_in = n_nodes_out

            # Output layer uses a linear activation because this model is designed for regression
        seq_stack.append(nn.Linear(n_nodes_in, n_targets))

        # Create the model
        self.model = nn.Sequential(*seq_stack)

        # Define the loss function
        self.loss_fn = nn.MSELoss()

        # Initialize the optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                           weight_decay=self.weight_decay)

    def train_iteration(self, dataloader_train):
        """
        Perform one training epoch.

        Parameters
        ----------
        dataloader_train : DataLoader
            Mini-batches of training data.

        Returns
        -------
        float
            Mean training loss across all samples.
        """

        loss_sum = 0
        n_samples = 0

        # Switch the model to training mode
        self.model.train()

        # Iterate over the batches created by the dataloader
        for x_batch_train, y_batch_train in dataloader_train:
            # Make a prediction on one batch
            y_batch_pred = self.model(x_batch_train)

            # Calculate the loss of one batch
            loss_batch = self.loss_fn(y_batch_pred, y_batch_train)

            # Compute gradients and update network weights based on loss from this batch
            loss_batch.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            # Cumulate the batch losses
            batch_size = x_batch_train.shape[0]
            loss_sum += loss_batch.item() * batch_size
            n_samples += batch_size

            # Calculate the overall loss of this epoch
        loss_train = loss_sum / n_samples

        return loss_train

    def valid_iteration(self, x_valid, y_valid):
        """
        Evaluate the model on the validation dataset.

        Parameters
        ----------
        x_valid : torch.Tensor
            Validation inputs.

        y_valid : torch.Tensor
            Validation targets.

        Returns
        -------
        float
            Validation loss.
        """

        # Switch the model to evaluation mode
        self.model.eval()

        # Disable gradient tracking during prediction
        with torch.no_grad():
            y_pred = self.model(x_valid)
            loss = self.loss_fn(y_pred, y_valid)

            # Convert PyTorch tensor to Python float
        loss_valid = loss.item()

        return loss_valid

class PolynomialRegression:
    def __init__(self, degree):
        self.degree = degree
        self.polynomial_features = PolynomialFeatures(
            degree=degree,
            include_bias=False
        )

        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.regression = LinearRegression()

    # train model using training data
    def fit(self, x, y):
        # generate polynomial features
        x_poly = self.polynomial_features.fit_transform(x)

        # standardise features and targets
        x_scaled = self.x_scaler.fit_transform(x_poly)
        y_scaled = self.y_scaler.fit_transform(y)

        # fit regression model
        self.regression.fit(x_scaled, y_scaled)

        return self

    def predict(self, x):
        x_poly = self.polynomial_features.transform(x)

        # standardise inputs
        x_scaled = self.x_scaler.transform(x_poly)

        # ake predictions of output variables
        y_pred_scaled = self.regression.predict(x_scaled)

        # convert predictions back to original units
        y_pred = self.y_scaler.inverse_transform(y_pred_scaled)

        return y_pred

class ModelC:
    def __init__(self, filepath=DATA, optimal_parameters=None, random_state=42):

        self.filepath = filepath
        self.optimal_parameters = optimal_parameters
        self.random_state = random_state

        self.input_columns = features
        self.target_columns = targets

        self.x = None
        self.y = None

        # polynomial degrees tested
        self.polynomial_degrees = [1, 2, 3, 4]

        # weight decay values tested
        self.weight_decay_values = [
            0,
            0.00001,
            0.0001,
            0.001,
            0.01
            ]

        # 4 fold CV
        self.n_splits = 4

        # max number training iteration in dataset
        self.epochs = EPOCHS

    def load_data(self, sample_size=None):
        df = pd.read_csv(self.filepath)

        if sample_size is not None:
            df = df.sample(n=sample_size, random_state=0)

        self.x = df.loc[:, self.input_columns].to_numpy()
        self.y = df.loc[:, self.target_columns].to_numpy()

        print("Dataset loaded successfully.")
        print("Observations:", len(df))
        print("Input features:", self.x.shape[1])
        print("Target variables:", self.y.shape[1])

        return self.x, self.y

    def calculate_metrics(self, y_true, y_pred):

        rmse = root_mean_squared_error(
            y_true,
            y_pred,
            multioutput="raw_values"
        )

        iqr = (
                np.quantile(y_true, 0.75, axis=0)
                - np.quantile(y_true, 0.25, axis=0)
        )

        if np.any(iqr == 0):
            raise ValueError("Cannot calculate NRMSE because an IQR is zero.")

        nrmse = rmse / iqr

        return rmse, nrmse

    def optimize_polynomial_regression(self):
        # create 4 fold CV splitter
        kf = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        results = []

        for degree in self.polynomial_degrees:
            print(f"\nTesting degree: {degree}")

            for fold, (train_index, valid_index) in enumerate(
                kf.split(self.x), start=1
            ):
                # separate into training and validation sets
                x_train = self.x[train_index]
                x_valid = self.x[valid_index]
                y_train = self.y[train_index]
                y_valid = self.y[valid_index]

                model = PolynomialRegression(degree)

                # measure training time
                start_time = time.perf_counter()
                model.fit(x_train, y_train)
                training_time = (time.perf_counter() - start_time)

                # make predictions for target variables
                y_pred = model.predict(x_valid)

                # calculate prediction error
                rmse, nrmse = self.calculate_metrics(
                    y_valid,
                    y_pred
                )

                # save results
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

        results_df = pd.DataFrame(results)

        results_df.to_csv("tables/polynomial_cv_results.csv", index=False, float_format="%.5f")

        metric_columns = [
            "Growth RMSE",
            "Death RMSE",
            "Production RMSE",
            "Growth NRMSE",
            "Death NRMSE",
            "Production NRMSE",
            "Training Time [s]"
        ]

        # find best polynomial degree
        summary = results_df.groupby("Degree")[
            metric_columns
        ].agg(["mean", "std"])

        summary.columns = [
            f"{metric} {statistic}"
            for metric, statistic in summary.columns
        ]

        summary = summary.reset_index()

        summary["Average NRMSE"] = summary[
            [
                "Growth NRMSE mean",
                "Death NRMSE mean",
                "Production NRMSE mean"
            ]
        ].mean(axis=1)

        # best degree is one that gives lowest nrmse
        optimal_degree = summary.loc[
            summary["Average NRMSE"].idxmin(),
            "Degree"
        ]

        self.optimal_degree = optimal_degree

        summary.to_csv("tables/polynomial_results.csv", index=False, float_format="%.5f")

        print("\nOptimal polynomial degree:", optimal_degree)
        print(summary.to_string(index=False))

        self.plot_polynomial_results(results_df)

        return results_df, summary, optimal_degree

    def plot_polynomial_results(self, results):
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
        plt.xticks(self.polynomial_degrees)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig("figures/polynomial_degree_analysis.png", dpi=300)

        plt.close()

        # for actual vs predicted
        kf = KFold(
            n_splits=4,
            shuffle=True,
            random_state=self.random_state
        )

        y_actual_all = []
        y_predicted_all = []

        for train_idx, val_idx in kf.split(self.x):
            x_train, x_val = self.x[train_idx], self.x[val_idx]
            y_train, y_val = self.y[train_idx], self.y[val_idx]

            model = PolynomialRegression(
                degree=self.optimal_degree
            )

            model.fit(x_train, y_train)

            y_pred = model.predict(x_val)

            y_actual_all.append(y_val)
            y_predicted_all.append(y_pred)

        y_actual_all = np.vstack(y_actual_all)
        y_predicted_all = np.vstack(y_predicted_all)

        target_names = [
            "Growth Rate",
            "Death Rate",
            "Production Rate"
        ]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for i, ax in enumerate(axes):
            ax.scatter(
                y_actual_all[:, i],
                y_predicted_all[:, i],
                alpha=0.5
            )

            min_val = min(
                y_actual_all[:, i].min(),
                y_predicted_all[:, i].min()
            )

            max_val = max(
                y_actual_all[:, i].max(),
                y_predicted_all[:, i].max()
            )

            ax.plot(
                [min_val, max_val],
                [min_val, max_val],
                "--",
                label="Perfect Prediction"
            )

            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.set_title(target_names[i])
            ax.legend()
            ax.grid(alpha=0.3)

        fig.suptitle(
            f"Actual vs Predicted Values "
            f"(Polynomial Degree {self.optimal_degree})"
        )

        plt.tight_layout()

        plt.savefig("figures/polynomial_actual_vs_predicted.png", dpi=300)

        plt.close()

    def optimize_weight_decay(self):
        # use 4 fold cv
        kf = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        results = []

        for weight_decay in self.weight_decay_values:

            print(f"\nTesting weight decay: {weight_decay}")

            for fold, (train_index, valid_index) in enumerate(
                    kf.split(self.x), start=1
            ):
                # separate training and validation data
                x_train = self.x[train_index]
                x_valid = self.x[valid_index]

                y_train = self.y[train_index]
                y_valid = self.y[valid_index]

                # make random operations reproducible
                torch.manual_seed(self.random_state + fold)
                np.random.seed(self.random_state + fold)

                # pull optimal parameters from model A and B
                model = FullyConnectedNeuralNetwork(
                    hidden_layers=self.optimal_parameters["hidden_layers"],
                    activation=self.optimal_parameters["activation"],
                    learning_rate=self.optimal_parameters["learning_rate"],
                    batch_size=self.optimal_parameters["batch_size"],
                    weight_decay=weight_decay,
                    epochs=self.epochs,
                    random_state=self.random_state + fold,
                    verbose=False
                )

                # train and measure training time
                start_time = time.perf_counter()

                model.fit(x_train, y_train)

                training_time = time.perf_counter() - start_time

                # predict validation data
                y_pred = model.predict(x_valid)

                # calculate rmse and nrmse
                rmse, nrmse = self.calculate_metrics(
                    y_valid,
                    y_pred
                )

                # save results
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

        # convert results into a data frame
        results_df = pd.DataFrame(results)

        results_df.to_csv("tables/weight_decay_cv_results.csv", index=False, float_format="%.5f")

        # calculate mean and stdv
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

        # calculate avg nrmse across targets
        summary["Average NRMSE"] = summary[
            [
                "Growth NRMSE mean",
                "Death NRMSE mean",
                "Production NRMSE mean"
            ]
        ].mean(axis=1)

        # best weight decay is one with lowest average nrmse
        optimal_weight_decay = summary.loc[
            summary["Average NRMSE"].idxmin(),
            "Weight Decay"
        ]

        self.optimal_weight_decay = optimal_weight_decay

        summary.to_csv("tables/weight_decay_results.csv", index=False, float_format="%.5f")

        print("\nOptimal weight decay:", optimal_weight_decay)
        print(summary.to_string(index=False))

        self.plot_weight_decay_results(results_df)

        return results_df, summary, optimal_weight_decay

    def plot_weight_decay_results(self, results):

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

        plt.savefig("figures/weight_decay_analysis.png", dpi=300)
        plt.close()

        # for learning curves
        kf = KFold(
            n_splits=4,
            shuffle=True,
            random_state=self.random_state
        )

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()

        for fold, (train_index, valid_index) in enumerate(
                kf.split(self.x), start=1
        ):
            # split data
            x_train, x_valid = self.x[train_index], self.x[valid_index]
            y_train, y_valid = self.y[train_index], self.y[valid_index]

            # use optimal parameters for neural network
            model = FullyConnectedNeuralNetwork(
                hidden_layers=self.optimal_parameters["hidden_layers"],
                activation=self.optimal_parameters["activation"],
                learning_rate=self.optimal_parameters["learning_rate"],
                batch_size=self.optimal_parameters["batch_size"],
                weight_decay=self.optimal_weight_decay,
                epochs=self.epochs,
                random_state=self.random_state + fold,
                verbose=False
            )

            # train model
            model.fit(x_train, y_train)

            # retrieve loss histories
            training_loss = model.loss_train_history
            validation_loss = model.loss_valid_history

            # plot losses
            epochs = range(1, len(training_loss) + 1)

            axes[fold - 1].plot(
                epochs,
                training_loss,
                label="Training loss"
            )

            axes[fold - 1].plot(
                epochs,
                validation_loss,
                label="Validation loss"
            )

            axes[fold - 1].set_title(f"Fold {fold}")
            axes[fold - 1].set_xlabel("Epoch")
            axes[fold - 1].set_ylabel("Loss (MSE)")
            axes[fold - 1].legend()
            axes[fold - 1].grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            "figures/model_c_learning_curves.png",
            dpi=300
        )

        plt.close()