PYTHON ?= python
EXP ?= E0_none

.PHONY: tables figures status prep train

# These read the committed results and need no images, weights or GPU.
tables:
	$(PYTHON) -m scripts.aggregate
	$(PYTHON) -m scripts.compare_runs --baseline E0_none --others E1_fixed E2_adaptive E3_simam E3b_none_simam
	$(PYTHON) -m scripts.operating_point
	$(PYTHON) -m scripts.selective_agg

figures:
	$(PYTHON) -m scripts.fig_q_distribution --variants-root results/clahe

status:
	$(PYTHON) -m scripts.run_phase1 status

# Downloads the dataset (over 20 GB of disk while unpacking) and builds variants/.
prep:
	$(PYTHON) -m scripts.run_phase1 prep

# Needs a GPU. Example: make train EXP=E3_simam
train:
	$(PYTHON) -m scripts.run_phase1 train $(EXP)
