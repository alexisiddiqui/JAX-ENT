#!/usr/bin/env bash
# Styled free-energy plots for one offset run (same settings as the 2026-12-02 restyle of the scale runs):
#   _plot_offset_20261207.sh <name>   name in shaw tris1.0us control1.0us tris0.5us control0.5us tris0.25us control0.25us
# Row D (ddF vs Tris_only) threshold: 50 frames for the full Tris-/control-MD (108k frames) and 4 for Shaw-MD (8993), as
# lowered on 2026-12-02 for the standard composites; the truncations keep 100 (fig 6 has no row D).
set -eu
WT=/home/alexi/Documents/JAX-ENT/.claude/worktrees/asyn-offset
cd "$WT"; export PYTHONPATH=$WT
PY=/home/alexi/Documents/JAX-ENT/.venv/bin/python
DA=$WT/jaxent/examples/4_aSyn/data; T=$DA/_aSyn/tris_MD; C=$DA/_aSyn/control_MD; S=$DA/_aSyn/shaw_MD
case $1 in
  shaw)          FD=$S/features;          X=$S/shaw_all_combined.xtc;          P=$S/shaw_top.pdb;           CL=$DA/_cluster_inertia_shaw;          MF=4;;
  tris1.0us)     FD=$T/features;          X=$T/tris_all_combined.xtc;          P=$T/md_mol_center_coil.pdb; CL=$DA/_cluster_inertia;               MF=50;;
  tris0.5us)     FD=$T/features_0.5us;    X=$T/tris_all_combined_0.5us.xtc;    P=$T/md_mol_center_coil.pdb; CL=$DA/_cluster_inertia_tris_0.5us;    MF=100;;
  tris0.25us)    FD=$T/features_0.25us;   X=$T/tris_all_combined_0.25us.xtc;   P=$T/md_mol_center_coil.pdb; CL=$DA/_cluster_inertia_tris_0.25us;   MF=100;;
  control1.0us)  FD=$C/features;          X=$C/control_all_combined.xtc;       P=$C/md_with_chain.pdb;      CL=$DA/_cluster_inertia_control;       MF=50;;
  control0.5us)  FD=$C/features_0.5us;    X=$C/control_all_combined_0.5us.xtc; P=$C/md_with_chain.pdb;      CL=$DA/_cluster_inertia_control_0.5us; MF=100;;
  control0.25us) FD=$C/features_0.25us;   X=$C/control_all_combined_0.25us.xtc; P=$C/md_with_chain.pdb;     CL=$DA/_cluster_inertia_control_0.25us; MF=100;;
  *) echo "unknown $1"; exit 2;;
esac
# optional 2nd arg: run dir, e.g. _resPF_offset71_seqclu3_<name>_SigmaMSE_2000_20261208 (anchor 71-76 runs)
RUN=${2:-_resPF_offset_seqclu3_$1_SigmaMSE_2000_20261207}
E=$WT/jaxent/examples/4_aSyn/fitting/$RUN/_selection/_extracted
$PY jaxent/examples/4_aSyn/analysis/plot_feature_distributions_aSyn_conditions.py --absolute-paths --extracted-dir $E \
  --output-dir $E/plots_feature_distributions_styled --plots free_energy \
  --feature-npz $FD/features.npz --topology-json $FD/topology.json --top-pdb $P --traj-xtc $X \
  --cluster-labels-npy $CL/cluster_labels.npy --shape-axes-npy $CL/shape_axes.npy --ctail-rg-npy $CL/ctail_rg.npy \
  --macro-cluster-labels-npy $CL/coarse_cluster_labels.npy --ddf-min-frames $MF \
  --metrics ruleD_gci ruleD_gci_ens val_mse_min val_sigma_mse_min
