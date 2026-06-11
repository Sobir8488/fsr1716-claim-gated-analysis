# Claim-gated Gaia--HST/MGCS analysis software for FSR 1716

Version: 1.0.0  
Prepared: 2026-06-11

This software package contains Python scripts used to generate the processed diagnostic products for the claim-gated Gaia--HST/MGCS analysis of FSR 1716 (VVV-GC05). Filenames are descriptive and do not include subjective labels such as journal-rank or quality-level tags.

## Package structure

- `scripts/acquisition/`: optional scripts for obtaining MGCS/HST layers, photometry, artificial-star tests, and related inputs.
- `scripts/conversion/`: conversion scripts for MIST isochrones and artificial-star completeness grids.
- `scripts/analysis/`: main claim-gated pipeline and follow-up diagnostic tests.
- `scripts/reporting/`: scripts that assemble final summary tables and claim matrices.
- `docs/RUN_ORDER.md`: suggested workflow order.
- `examples/run_main_pipeline.sh`: example command for the main pipeline.
- `requirements.txt` and `environment.yml`: minimal Python environment specifications.

## External inputs

This package does not redistribute raw Gaia, MGCS/HST, artificial-star, or MIST files. Those inputs should be obtained from their official archive services. The processed-products dataset DOI contains the machine-readable outputs generated from the workflow.

## Suggested citation

Turaev, S. J. et al. (2026). Claim-gated Gaia--HST/MGCS analysis software for FSR 1716. Zenodo. DOI: to be assigned.

## License

The software is released under the MIT License.
