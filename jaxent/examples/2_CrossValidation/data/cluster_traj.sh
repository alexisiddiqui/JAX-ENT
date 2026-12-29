#!/usr/bin/env bash
# MoPrP structural clustering (500 representatives per AF2 pool). Read this note before rerunning or refactoring.
#
# Which code made which pools
#   MoPrP101 pools used in the thesis (data/_archived_MoPrP101/_cluster_MoPrP{,_filtered}, 2025-11-16): the LEGACY
#     chunked-IPCA script, i.e. jaxent/cli/efficient_k_cluster.py at commit cbda875, plus one uncommitted rule (a cluster
#     of <= 2 frames takes its first frame as representative). It projects each 100-frame chunk with the PCA fitted
#     so far, so the result depends on frame order (pLDDT order here). With OPENBLAS_NUM_THREADS=1 it reproduces
#     both archived pools byte for byte. MSAss used --num_components 10, Filtered 20 (the first command below says 20).
#   MoPrP109 pools (data/_cluster_MoPrP{,_filtered}, 2026-09-11): the CURRENT jaxent-kCluster (incremental PCA
#     fitted on all frames, then projected; 20 components). Rerunning it reproduces frame_to_cluster.csv byte for byte.
#   The current method is the supported first-party method. Keep the legacy script only to regenerate the
#     MoPrP101 pools; do not use it for new work.
#
# Why the switch does not invalidate the MoPrP experiments
#   PUF-state counts of the 500 representatives (stage-2 rules, MoPrP_rules_spec.json, median centres frozen from each
#   pool's archived representatives), mean +- sd over MiniBatchKMeans seeds 42, 0, 1, 2, 3. The PCA method and the
#   frame order change the counts by less than the seed spread; every method over-samples the rare states about 2x.
#   Computed 2026-12-29 in a clean worktree of 63c3b81 (uv sync --frozen, sklearn 1.6.1, numpy 2.2.1,
#   OPENBLAS_NUM_THREADS=1); two independent passes gave identical output. "Chunked" rows use a reimplementation of
#   the legacy loop, which is within the seed spread of the archived pool but not byte-identical to it.
#
#   MoPrP101 MSAss (12,700 frames, 10 components)
#                                      folded   PUF1   PUF2   s3     s4
#     pool share (scaled to 500)       437      42     6.0    6.5    7.4
#     chunked (legacy), pLDDT order    395+-7   65+-8  11+-4  13+-2  15+-1
#     fit-first IPCA (current)         390+-7   68+-3  12+-5  13+-1  17+-1
#     full PCA                         392+-7   66+-2  11+-4  12+-2  17+-2
#     chunked, 3 random orders         382-391  70-77  9-11   12-13  16-17
#     chunked, ordered by RMSD         394+-9   69+-4  9+-3   10+-3  17+-3
#     current jaxent-kCluster, seed 42 391      68     14     11     16
#     archived thesis pool             392      72     10     11     15
#
#   MoPrP109 MSAss (12,700 frames, 20 components unless noted)
#                                      folded   PUF1   PUF2   s3     s4     s5
#     pool share (scaled to 500)       438      42     7.2    6.1    5.9    0.2
#     archived 109 pool (current)      400      56     14     13     17     0
#     chunked (legacy), pLDDT order    390+-10  68+-9  14+-1  15+-3  13+-3  0.8
#     fit-first IPCA (current)         393+-6   65+-6  15+-2  12+-2  15+-4  1.0
#     full PCA                         392+-10  66+-9  14+-2  12+-2  15+-3  1.0
#     any method, 10 components        384-398  60-74  14-17  11-14  12-16  0.2-1.2
#
#   Filtered pools: the same picture (PUF1 61-73 representatives against a pool share of 41, PUF2 3-7 against 2.5-2.8).
#
# TODO (refactor): the commands below use absolute paths, and the 109 commands write to the same output directories
# as the 101 commands.
jaxent-kCluster --topology_path /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP_max_plddt_4334.pdb \
--trajectory_paths /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP_plddt_ordered.xtc \
--output_dir /home/alexi/Documents/JAX-ENT/jaxent/examples/2_CrossValidation/data/_cluster_MoPrP \
--number_of_clusters 500 \
--num_components 20 

jaxent-kCluster --topology_path /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP_max_plddt_4334.pdb \
--trajectory_paths /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP_plddt_ordered_all_filtered.xtc \
--output_dir /home/alexi/Documents/JAX-ENT/jaxent/examples/2_CrossValidation/data/_cluster_MoPrP_filtered \
--number_of_clusters 500 \
--num_components 20 


jaxent-kCluster --topology_path /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP109/MoPrP109_s20_r1_msa1-127_n12700_do1_20260904_191954_protonated_max_plddt_1627.pdb \
--trajectory_paths /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP109/MoPrP109_s20_r1_msa1-127_n12700_do1_20260904_191954_protonated_plddt_ordered.xtc \
--output_dir /home/alexi/Documents/JAX-ENT/jaxent/examples/2_CrossValidation/data/_cluster_MoPrP \
--number_of_clusters 500 \
--num_components 20 

jaxent-kCluster --topology_path /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP109/MoPrP109_s20_r1_msa1-127_n12700_do1_20260904_191954_protonated_max_plddt_1627.pdb \
--trajectory_paths /home/alexi/Documents/xFold_Sampling/af_sample/MoPrP109/MoPrP109_s20_r1_msa1-127_n12700_do1_20260904_191954_protonated_plddt_ordered_all_filtered.xtc \
--output_dir /home/alexi/Documents/JAX-ENT/jaxent/examples/2_CrossValidation/data/_cluster_MoPrP_filtered \
--number_of_clusters 500 \
--num_components 20 

