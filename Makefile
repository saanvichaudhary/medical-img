PYTHON ?= python

.PHONY: data preprocess smoke baseline

data:
	$(PYTHON) src/data.py

preprocess:
	$(PYTHON) src/preprocess.py

# Whole pipeline on 40 train / 16 test images. Checks that it runs, not accuracy.
smoke:
	$(PYTHON) src/data.py --smoke
	$(PYTHON) src/preprocess.py --smoke
	$(PYTHON) src/train.py --smoke --variant adaptive

# Full run without CLAHE. Needs `make data preprocess` first, and a GPU.
baseline:
	$(PYTHON) src/train.py --variant none
