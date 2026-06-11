#!/usr/bin/env bash
set -euo pipefail

python scripts/analysis/10_run_fsr1716_claim_gated_analysis.py \
  --root . \
  --out outputs_FSR1716_claim_gated_mgcs_hst_iso_ast \
  --hst-photometry mgcs/FSR1716_MGCS_HST_photometry.csv \
  --official-isochrone isochrones/FSR1716_MIST_F606W_F814W.csv \
  --make-plots
