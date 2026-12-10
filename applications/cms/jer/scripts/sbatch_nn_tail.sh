#!/bin/bash
# The jernn network with wide Gaussian tail components (train_nn.py --tails N) on the whole UL18
# export: J = 10, no monotonicity penalty, otherwise as fig/nn_pt_eta_full2 / full3 (40 epochs of the
# OneCycle schedule, seed 0: the same rows and the same validation split).  Two runs (array):
#
#     0: --tails 1   the clean comparison with full2 / full3
#     1: --tails 2   room for a shoulder component next to the wide one (the cell fits put the second
#                    component in the left shoulder, m ~ 0.63-0.8, s ~ 0.13)
#
# --patience 40 (= --epochs) switches the early stop off: the first tail run (fig/nn_pt_eta_full_tail)
# stopped at epoch 23 with the learning rate still at 8e-4, before the annealing phase that gave
# full2 / full3 ~3.5e-4 per event in the validation nll; best.pt is still the best validation epoch.
# Submit FROM THE SCRIPTS DIRECTORY:
#
#     sbatch sbatch_nn_tail.sh                 (both runs; --array=0 or --array=1 for one)
#
# Time: the first tail run took ~620 s per epoch (40 epochs ~ 7 h); 12 h with QOS medium.
# Memory: all 519 M rows are held (~15 GB plus copies): 128 GB as for the earlier full runs.
# Then compare with full2 and full3 row by row (paired errors) and in the cells:
#
#     sbatch --qos=medium --mem=128G --time=12:00:00 sbatch_quantiles_nn.sh \
#         --model tail1=fig/nn_pt_eta_full_tail1_p40/best.pt tail2=fig/nn_pt_eta_full_tail2_p40/best.pt \
#         full2=fig/nn_pt_eta_full2/best.pt full3=fig/nn_pt_eta_full3/best.pt --outdir fig/nn_tail_p40_vs_full23
#     sbatch sbatch_plot_nn_cells.sh --rows --model tail1=fig/nn_pt_eta_full_tail1_p40/best.pt \
#         tail2=fig/nn_pt_eta_full_tail2_p40/best.pt full2=fig/nn_pt_eta_full2/best.pt \
#         full3=fig/nn_pt_eta_full3/best.pt --outdir fig/nn_tail_p40_cells
#
# The inputs are only read.  Logs: jer-nn-tail-<jobid>_<index>.log in the submit directory.
#SBATCH --job-name=jer-nn-tail
#SBATCH --partition=g
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1
#SBATCH --output=jer-nn-tail-%A_%a.log
. /software/f2022/software/mamba/24.3.0-0/etc/profile.d/conda.sh && conda activate hephy-ml-gpu-claude
cd "${SLURM_SUBMIT_DIR:-.}"

FILES="/scratch-cbe/users/robert.schoefbeck/Jets/jer_export_UL18/jer_UL18_HT*.npz"
#      name               tails
RUNS=("full_tail1_p40     1"
      "full_tail2_p40     2")
read -r NAME NT <<< "${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"

python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "run $NAME: J 10, no penalty, $NT tail component(s), all rows, patience 40"; date
time python3 -u train_nn.py --files "$FILES" --cond genpt:log receta:abs --fraction 1 \
    --J 10 --tails "$NT" --epochs 40 --patience 40 --outdir "fig/nn_pt_eta_$NAME" "$@"
echo FIT_DONE; date
