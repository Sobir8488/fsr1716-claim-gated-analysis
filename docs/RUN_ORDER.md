# Recommended run order

The scripts are numbered by their intended role. Acquisition scripts are optional if the user already has the external Gaia, MGCS/HST, artificial-star, and MIST input files.

1. Acquisition: `scripts/acquisition/01--04_*`
2. Conversion: `scripts/conversion/05--06_*`
3. Main analysis: `scripts/analysis/10_run_fsr1716_claim_gated_analysis.py`
4. Mass-function and systematic tests: `scripts/analysis/11--19_*`
5. Structure and coordinate correction: `scripts/analysis/20--21_*`
6. Reporting products: `scripts/reporting/30--31_*`

The processed-products dataset package contains the machine-readable outputs produced by this workflow.
