"""Run the project in Colab with a GPU. Paste into a cell, or split at the # %% marks.

The repo is cloned to Google Drive, so trained weights survive a disconnect.
"""

# %% Get the code
import os
import subprocess
import sys

from google.colab import drive

REPO = "https://github.com/saanvichaudhary/medical-img.git"
WORK = "/content/drive/MyDrive/medical-img"

drive.mount("/content/drive")
if not os.path.isdir(os.path.join(WORK, ".git")):
    subprocess.run(["git", "clone", REPO, WORK], check=True)


def run(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "scripts.run_phase1", *args], cwd=WORK, check=True)


# %% Download the dataset and build the CLAHE variants
run("prep")

# %% Train one experiment (three seeds). Use one experiment per sitting.
# results/ already holds the committed runs, and finished runs are skipped.
# Add "--force" to train again; that overwrites the committed files.
run("train", "E0_none")

# %% See what is done
run("status")
