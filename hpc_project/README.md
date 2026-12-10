# Original KU HPC Project Files

This directory mirrors the original `~/research/project14` experiment workspace. Scripts, SLURM submissions, CSV results and selected job logs preserve their original names and relative paths so the original run commands remain understandable.

Use `python -u exp21_check.py --mode smoke` and `python -u exp22_unseen_validation.py --mode smoke` to validate the final pipeline on a configured CUDA GPU. See repository `docs/reproduction_guide.md` before running.

`models/distilgpt2/model.safetensors` and Python cache files are not version-controlled; obtain the original model from the documented provider. The final runtime requires `wiki.valid.tokens` and `wiki.test.tokens` in this directory. They are third-party data, not a new corpus produced by this project.

**Integrity note:** script revisions and results have been copied from the user's full HPC Drive archive; do not interpret successful source transfer as a fresh execution validation.
