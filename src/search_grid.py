"""Hyperparameter grid shared by the forecasting search and Slurm scripts."""

from itertools import product


BATCH_SIZE_VALUES = (32, 64)
DROPOUT_VALUES = (0.0, 0.1)
LR_VALUES = (1e-3, 5e-3)
SEARCH_CONFIGURATIONS = tuple(product(BATCH_SIZE_VALUES, DROPOUT_VALUES, LR_VALUES))
GRID_DIRECTORY = f"grid_{len(SEARCH_CONFIGURATIONS)}"


if __name__ == "__main__":
    print(len(SEARCH_CONFIGURATIONS))
