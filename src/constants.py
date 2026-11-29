# Shared project constants

from pathlib import Path

DATA = "datasets/dataset_cell_growth_7factor.csv"

features = [
    "Temperature [C]",
    "pH",
    "Glucose [mM]",
    "Glutamine [mM]",
    "Lactate [mM]",
    "Ammonia [mM]",
    "Viable Cell Density [cells/mL]",
]

targets = [
    "Specific Growth Rate [d^-1]",
    "Specific Death Rate [d^-1]",
    "Specific Production Rate [pg cell^-1 d^-1]",
]

RANDOM_STATE = 0
EPOCHS = 300
LEARNING_RATE = 0.001
BATCH_SIZE = 1024
WEIGHT_DECAY = 0.0
SAMPLE_SIZE = None  # None uses the complete dataset

# model a candidate architectures and activation functions
HIDDEN_LAYERS = [
    (16, 16), (32, 32), (64, 16), (64, 64),
    (16, 16, 16), (16, 32, 16), (32, 32, 32), (32, 64, 32),
    (64, 64, 64), (64, 32, 16),
    (8, 16, 32, 16), (16, 32, 32, 16), (32, 64, 64, 32),
    (64, 64, 32, 16), (16, 32, 64, 32, 16),
    (32, 64, 64, 32, 16), (64, 64, 32, 16, 8),
    (16, 32, 64, 32, 16, 8), (32, 64, 64, 64, 32, 16),
    (64, 64, 64, 32, 16, 8),
]

ACTIVATIONS = ["sigmoid", "tanh", "relu", "leakyrelu"]

# model B searches only these two values after A's choices are supplied
LEARNING_RATES = [0.001, 0.01]
BATCH_SIZES = [512, 1024]

# model C: weight-decay candidates
WEIGHT_DECAY_VALUES = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
POLYNOMIAL_DEGREES = [1, 2, 3, 4]
N_SPLITS = 4