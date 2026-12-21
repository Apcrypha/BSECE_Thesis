To activate the venv run this on the terminal
    venv\Scripts\Activate.ps1

To deactivate the venv run this inside the venv
    deactivate

To create a requirements run this inside the venv
    python -m pip freeze > requirements.txt

To install the requirements run this insidethe venv
    pip install -r requirements.txt

## PM2.5 hyperparameter tuning

`Training Models/Tuner PM2.5 SVR GPU.py` uses Optuna's Tree-structured
Parzen Estimator (TPE) Bayesian optimizer to tune the linear, RBF, polynomial,
and sigmoid SVR models with NVIDIA RAPIDS cuML and the CUDA GPU. It uses
`PM2.5_Basic.csv` for five-fold CV and final fitting, then reports test metrics
on `PM2.5_Meta.csv`. The train/test CSV paths are resolved relative to the
script, so run location does not matter.

An optional GPU Random Forest Regressor (RFR) search is also available. Set
`TUNE_RFR = True` in the script to run 30 Bayesian trials for RFR after any
enabled SVR searches. Set `KERNELS_TO_TUNE = []` to skip SVR entirely and run
only RFR. The RFR uses cuML on the same PM2.5 training/test datasets and
five-fold CV.
Its study and JSON results are saved in
`CSV_Results/PM2.5_RFR_Tuning/` (the GPU study uses
`optuna_studies_gpu.db`), and the tuned model is saved as
`Output Models/PM2.5_Base_rf_gpu_model.joblib`. Load this cuML model from the
RAPIDS environment; it does not replace the existing scikit-learn CPU model.

RAPIDS cuML runs on Linux or Windows 11 through WSL2, not the normal Windows
Python interpreter. The RTX 4060 is visible in this project's WSL Ubuntu, so
create a RAPIDS environment there (or use the
[RAPIDS installation selector](https://docs.rapids.ai/install/) if it reports
that a newer package command is needed):

```bash
conda create -n rapids-svr -c rapidsai -c conda-forge \
  python=3.12 cuml cupy pandas cuda-version=12
conda activate rapids-svr
python -m pip install optuna
cd "/mnt/c/Users/fgclg/CIT/BSECE/4th Year(SY 25-26)/BSECE_Thesis/ML Training"
nvidia-smi
python "Training Models/Tuner PM2.5 SVR GPU.py"
```

Run the command in a WSL terminal (or a VS Code WSL window), not a normal
Windows PowerShell terminal. If `conda` is not installed inside WSL, install
Miniforge there first; from the project folder run
`bash Miniforge3-Linux-x86_64.sh`, finish its prompts, and open a new WSL
terminal before creating the environment.

`TRIALS_PER_KERNEL` controls the target completed Bayesian trials for each SVR
kernel (default 100). Results are saved in
`CSV_Results/PM2.5_SVR_GPU_Tuning/` as per-kernel JSON files and
`best_hyperparameters_summary.json`. GPU/solver differences mean results may
differ from scikit-learn.

The PM10 GPU tuner (`Training Models/Tuner PM10 SVR GPU.py`) uses Optuna's
Tree-structured Parzen Estimator (TPE) Bayesian optimizer with five-fold CV.
It adaptively searches the C, epsilon, gamma, degree, and coef0 domains that
apply to each kernel; it no longer enumerates the Cartesian grid. This finds
strong candidates efficiently, but does not guarantee the mathematical
global optimum. It uses float32 GPU arrays; results may differ slightly from
float64.

`TRIALS_PER_KERNEL` is the target number of completed trials per kernel
(default 100). Studies are stored in
`CSV_Results/PM10_SVR_GPU_Tuning/optuna_studies.db`; if a run is interrupted,
running it again continues each enabled kernel until that target is reached.
Increase `TRIALS_PER_KERNEL` for a broader search. Results are saved as
per-kernel JSON files and `best_hyperparameters_summary.json`; no text
hyperparameter files are generated. Enable or skip kernels by editing
`KERNELS_TO_TUNE` (comment out any kernel you do not want to run).



## Run Tuner

1. open WSL
2. run
    conda activate rapids-svr
3. run
    python "Training Models/Tuner PM2.5 SVR GPU.py"
4. to tune PM10 with Bayesian search, run
    python "Training Models/Tuner PM10 SVR GPU.py"
