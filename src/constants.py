# =======================================================================
# CONSTANTS
# Define constant values that do not change throughout your program.
# =======================================================================

PH_LIMITS = (6.8, 7.2)
TEMPERATURE_LIMITS = (35.0, 37.0)
DATA= "datasets/dataset_cell_growth_7factor.csv"
features=[
    "Temperature [C]",
    "pH",
    "Glucose [mM]",
    "Glutamine [mM]",
    "Lactate [mM]",
    "Ammonia [mM]",
    "Viable Cell Density [cells/mL]",
    ]
targets=[
    "Specific Growth Rate [d^-1]",
    "Specific Death Rate [d^-1]",
    "Specific Production Rate [pg cell^-1 d^-1]",
]

sample_size=25600
epoch_values=[100, 200, 400, 500, 700, 900, 1000]

