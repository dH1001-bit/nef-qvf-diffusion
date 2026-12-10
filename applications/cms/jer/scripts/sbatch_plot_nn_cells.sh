#!/bin/bash
# Cell plots of jernn networks against the data (plot_nn_cells.py) as a Slurm job.  Submit FROM THE
# SCRIPTS DIRECTORY; all arguments go to plot_nn_cells.py, e.g. the lambda comparison, exact (rows):
#
#     sbatch sbatch_plot_nn_cells.sh --rows --model lam0=fig/nn_scan/J8/best.pt \
#         lam100=fig/nn_scan/J8_lam100_p40/best.pt lam1000=fig/nn_scan/J8_lam1000_p40/best.pt \
#         lam10000=fig/nn_scan/J8_lam10000_p40/best.pt full3=fig/nn_pt_eta_full3/best.pt \
#         --palette ordinal --outdir fig/nn_lambda_cells_rows
#
# The rows are the validation split of the first --model (10 % runs: ~5 M rows, a few GB).
# The inputs are only read.  The log is jer-cells-<jobid>.log in the submit directory.
#SBATCH --job-name=jer-cells
#SBATCH --partition=g
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=jer-cells-%j.log
. /software/f2022/software/mamba/24.3.0-0/etc/profile.d/conda.sh && conda activate hephy-ml-gpu-claude
cd "${SLURM_SUBMIT_DIR:-.}"
echo "plot_nn_cells.py $@"; date
time python3 -u plot_nn_cells.py "$@" || exit 1
echo PLOTS_DONE; date
