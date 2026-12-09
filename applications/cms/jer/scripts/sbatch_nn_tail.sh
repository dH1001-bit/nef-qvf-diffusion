#!/bin/bash
# The jernn network with a wide Gaussian tail component (train_nn.py --tails 1) on the whole UL18
# export: J = 10, no monotonicity penalty, otherwise as fig/nn_pt_eta_full2 / full3 (40 epochs of the
# OneCycle schedule, patience 6, seed 0: the same rows and the same validation split).  The tail
# component carries the heavy tails, which the pure Born density builds from zeros of h near the
# real axis (the bumps; fit_tail_mixture_cells.py: one component removes them in every tested cell).
# Submit FROM THE SCRIPTS DIRECTORY:
#
#     sbatch sbatch_nn_tail.sh
#
# Time: full2 (J 8) took 7.7 h, full3 (J 10 with the penalty) 13.5 h for the 40 epochs; hence 24 h.
# Memory: all 519 M rows are held (~15 GB plus copies): 128 GB as for the earlier full runs.
# Then compare with full2 and full3 row by row (paired errors) and in the cells:
#
#     sbatch --mem=128G --time=12:00:00 sbatch_quantiles_nn.sh --model tail=fig/nn_pt_eta_full_tail/best.pt \
#         full2=fig/nn_pt_eta_full2/best.pt full3=fig/nn_pt_eta_full3/best.pt --outdir fig/nn_tail_vs_full23
#     sbatch sbatch_plot_nn_cells.sh --rows --model tail=fig/nn_pt_eta_full_tail/best.pt \
#         full2=fig/nn_pt_eta_full2/best.pt full3=fig/nn_pt_eta_full3/best.pt --outdir fig/nn_tail_cells
#
# The inputs are only read.  The log is jer-nn-tail-<jobid>.log in the submit directory.
#SBATCH --job-name=jer-nn-tail
#SBATCH --partition=g
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --output=jer-nn-tail-%j.log
. /software/f2022/software/mamba/24.3.0-0/etc/profile.d/conda.sh && conda activate hephy-ml-gpu-claude
cd "${SLURM_SUBMIT_DIR:-.}"

FILES="/scratch-cbe/users/robert.schoefbeck/Jets/jer_export_UL18/jer_UL18_HT*.npz"

python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "train_nn.py: J 10, no penalty, 1 tail component, all rows"; date
time python3 -u train_nn.py --files "$FILES" --cond genpt:log receta:abs --fraction 1 \
    --J 10 --tails 1 --outdir fig/nn_pt_eta_full_tail "$@"
echo FIT_DONE; date
