# One command per pipeline stage. Run everything from the repo root with the
# `climx` conda env active.

.PHONY: data preprocess climatology lps ffnn worldmodel holdout all verify submit cluster-%

# Download the Kaggle bundle and map it into data/lite/
data:
	@python -m climx_project.data download
	@python -m climx_project.data map-lite
	@python -m climx_project.data check

# Preprocess (train + test). ~10-30 min CPU.
preprocess:
	@python -m climx_project.preprocess

climatology:
	@python train.py experiment=climatology

lps:
	@python train.py experiment=lps

ffnn:
	@python train.py experiment=ffnn

worldmodel:
	@python train.py experiment=worldmodel

# Re-score a saved model on the SSP370 holdout without retraining:
# make holdout MODEL=unet [CKPT=results/models/unet/best-epoch=01.ckpt]
holdout:
	@python -m climx_project.holdout $(MODEL) $(if $(CKPT),--checkpoint $(CKPT),)

all: climatology lps ffnn

# make verify FILE=results/submissions/submission_ffnn.parquet
verify:
	@python -m climx_project.submission verify $(FILE)

# make submit FILE=results/submissions/submission_ffnn.parquet MSG="FFNN baseline"
submit:
	@python -m climx_project.submission submit $(FILE) "$(MSG)"

# Copy local TensorBoard logs into the tracked monitoring/ dir for teammates.
sync-tb:
	@rsync -a --delete results/runs/tensorboard/ monitoring/tensorboard/ 2>/dev/null || cp -r results/runs/tensorboard/* monitoring/tensorboard/
	@echo "synced -> monitoring/tensorboard/ (commit + push to share)"

# Cluster (see docs/CLUSTER.md): one tmux-backed stage per target.
# make cluster-train ARGS="--epochs 5"  passes extra args through.
cluster-%:
	@bash scripts/cluster/run.sh $* $(ARGS)

# Headless Kaggle GPU runs (launch from this terminal, no browser).
kaggle-push:
	@cd kaggle-headless && kaggle kernels push -p .

kaggle-status:
	@kaggle kernels status nonewanitchollakit/climx-unet-headless

kaggle-pull:
	@mkdir -p results/kaggle
	@kaggle kernels output -p results/kaggle nonewanitchollakit/climx-unet-headless --file-pattern '^outputs/'
	@echo "downloaded -> results/kaggle/outputs (scores.md, tb-logs.zip, submission parquet)"
	@echo "NOTE: --file-pattern grabs only the outputs/ dir — no data/, no repo clone."
