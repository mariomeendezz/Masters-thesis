# Quantum-enhanced architectures for multivariate time-series forecasting

This repository contains the code, results and figures I used for my master's thesis, *Quantum-enhanced architectures for multivariate time-series forecasting*. The experiments use a multivariate time series generated from coupled Mackey–Glass equations.

## Experiments and results

The three main folders in `results/` follow the experimental groups in the thesis. Each group has a matching file in `commands/` with the settings and seeds needed to rerun it.

1. **QRC Configurations** compares input encodings, reservoir sizes and observables for Quantum Reservoir Computing (QRC) with a ridge regression readout. [Results](results/1-%20QRC%20Configurations) · [Commands](commands/1-%20QRC%20Configurations.txt)
2. **Quantum and classical models** compares NN, LSTM and iTransformer with their quantum counterparts (QNN, QLSTM and iQTransformer) on raw multivariate inputs. [Results](results/2-%20Quantum%20and%20classical%20models) · [Commands](commands/2-%20Quantum%20and%20classical%20models.txt)
3. **QRC as Feature extractor** uses reservoir outputs as inputs to NN, LSTM and iTransformer. It also includes the iTransformer Raw Joint comparison, which uses raw inputs and a joint prediction head. [Results](results/3-%20QRC%20as%20Feature%20extractor) · [Commands](commands/3-%20QRC%20as%20Feature%20extractor.txt)

Groups 2 and 3 use a five-step input window and forecast horizons of 10 and 20 steps. Each horizon folder has a `hyperparameters_search/` directory and a `final_results/` directory with per-seed test metrics and prediction archives in `predictions/`. The `summarie.csv` files rank the search configurations or aggregate the final metrics, depending on the directory. Final test results use 20 seeds per classical model and 7 per quantum model.

## Setup

From the repository root, create a virtual environment with Python 3.12. On Linux or macOS, including on an HPC cluster, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the experiments

### Directly with Python

Run the commands for the desired group from the repository root. For groups 2 and 3, run the hyperparameter search first, then the final evaluations and the summary command. Each final evaluation reads the corresponding search CSV to select the training configuration. 

### On an HPC cluster with Slurm

The Slurm scripts submit the model searches and final evaluations as job arrays. Create the Linux `.venv` in the repository root and use that directory when submitting jobs. Set the account, partition, time limit and resources as required by your cluster. The scripts write job logs to `logs/slurm/`. [Slurm scripts](commands/slurm/)

For example, the following commands reproduce the classical model runs with and without QRC for horizon 10. Run each merge after the corresponding jobs have finished.

```bash
bash commands/slurm/submit_search.sh classical 10
python commands/slurm/merge_search.py 10 --group classical
bash commands/slurm/submit_final.sh classical 10
python commands/slurm/merge_final.py 10 --group classical
```

Use the corresponding command-list entries to regenerate the summaries after merging.


## Source files

- Classical and quantum forecasting architectures and their circuit layers. [models.py](src/models.py)
- Reservoir implementation, including its input encodings, observables and ridge readout. [quantum_reservoir.py](src/quantum_reservoir.py)
- Dataset generation, preprocessing, training and evaluation routines shared by the experiments. [utils.py](src/utils.py)
- Search grid for learning rate, dropout and batch size. [search_grid.py](src/search_grid.py)
- Experiment entry points. `qrc_experiments.py` runs the reservoir comparisons. The `forecasting_models_*` scripts handle search and final evaluation on raw inputs, and the `qrc_hybrid_*` scripts do the same with reservoir features. [experiments/](src/experiments/)
- Scripts for ranking hyperparameter configurations by validation loss and reporting final test metrics across seeds. [summarize_hyper_search.py](src/summarize_hyper_search.py) · [summarize_results.py](src/summarize_results.py)

## Figures

The `figures/` folder contains the PDFs generated for the thesis [Figures](figures/).

To regenerate the figures from the saved results, run `src/plots.ipynb`. For VS Code, install `ipykernel` in the virtual environment and select `.venv` as the notebook kernel. Use the repository root as the working directory and put `src/` on the Python import path so all PDFs are written to `figures/`. [Plotting notebook](src/plots.ipynb)

The code is available under the [MIT License](LICENCE.txt).
