To activate the venv run this on the terminal
    venv\Scripts\Activate.ps1

To deactivate the venv run this inside the venv
    deactivate

To create a requirements run this inside the venv
    python -m pip freeze > requirements.txt

To install the requirements run this insidethe venv
    pip install -r requirements.txt

## GPU SVR hyperparameter tuning (PM2.5)

`Training Models/Tuner PM2.5 SVR GPU.py` exhaustively searches the linear,
RBF, polynomial, and sigmoid SVR parameter grids using NVIDIA RAPIDS cuML and
the CUDA GPU. It uses `PM2.5_Basic.csv` for five-fold CV and final fitting,
then reports test metrics on `PM2.5_Meta.csv`. The train/test CSV paths are
resolved relative to the script, so run location does not matter.

RAPIDS cuML runs on Linux or Windows 11 through WSL2, not the normal Windows
Python interpreter. The RTX 4060 is visible in this project's WSL Ubuntu, so
create a RAPIDS environment there (or use the
[RAPIDS installation selector](https://docs.rapids.ai/install/) if it reports
that a newer package command is needed):

```bash
conda create -n rapids-svr -c rapidsai -c conda-forge \
  python=3.12 cuml cupy pandas cuda-version=12
conda activate rapids-svr
cd "/mnt/c/Users/fgclg/CIT/BSECE/4th Year(SY 25-26)/BSECE_Thesis/ML Training"
nvidia-smi
python "Training Models/Tuner PM2.5 SVR GPU.py"
```

Run the command in a WSL terminal (or a VS Code WSL window), not a normal
Windows PowerShell terminal. If `conda` is not installed inside WSL, install
Miniforge there first; from the project folder run
`bash Miniforge3-Linux-x86_64.sh`, finish its prompts, and open a new WSL
terminal before creating the environment.

The exhaustive grids contain 26,532 parameter combinations (132,660 CV fits,
plus four final fits), so the full search can still take time despite using a
GPU. Results are saved in
`CSV_Results/PM2.5_SVR_GPU_Tuning/`: one CSV per kernel with every CV score,
plus `best_hyperparameters.json` with the selected settings and test metrics.
The JSON parameters can be copied into the separate SVR training scripts.
GPU/solver differences mean results should be similar, not guaranteed
bit-for-bit identical to scikit-learn.



## Run Tuner

1. open WSL
2. run
    conda activate rapids-svr
3. run
    python "Training Models/Tuner PM2.5 SVR GPU.py"
