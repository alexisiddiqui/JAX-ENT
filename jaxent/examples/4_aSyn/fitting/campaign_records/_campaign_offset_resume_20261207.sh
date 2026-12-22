#!/usr/bin/env bash
# Session-independent fallback for _campaign_offset_20261207.sh: wait for the original campaign (PID $1) to exit,
# then rerun every ensemble whose campaign log lacks SCALE_CAMPAIGN_DONE (a killed run is redone from stage 1).
set -u
WT=/home/alexi/Documents/JAX-ENT/.claude/worktrees/asyn-offset
cd "$WT"
PY=/home/alexi/Documents/JAX-ENT/.venv/bin/python
D=/home/alexi/Documents/JAX-ENT/jaxent/examples/4_aSyn/data/_aSyn
F=$WT/jaxent/examples/4_aSyn/fitting
while kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "original campaign ended $(date +%T)"
ENS=("shaw:$D/shaw_MD/features"
     "tris1.0us:$D/tris_MD/features"
     "control1.0us:$D/control_MD/features"
     "tris0.5us:$D/tris_MD/features_0.5us"
     "control0.5us:$D/control_MD/features_0.5us"
     "tris0.25us:$D/tris_MD/features_0.25us"
     "control0.25us:$D/control_MD/features_0.25us")
for e in "${ENS[@]}"; do
  name=${e%%:*}; feat=${e#*:}
  out=$F/_resPF_offset_seqclu3_${name}_SigmaMSE_2000_20261207
  if grep -q SCALE_CAMPAIGN_DONE "${out}.campaign.log" 2>/dev/null; then echo "=== $name already done"; continue; fi
  echo "=== $name (resume) $(date +%T)"
  $PY $F/run_two_stage_BV_aSyn_conditions.py --stage1 scale20-80 --bv-approach offset --anchor 19-21,71-76 \
      --loss SigmaMSE --precision-name precision_measured.npz --split-type seqclu3_strat_segment_noNtip \
      --features-dir "$feat" --n-steps 2000 --jobs 10 --out "$out" > "${out}.campaign.log" 2>&1
  echo "=== $name exit $? $(date +%T)"
done
echo RESUME_DONE
