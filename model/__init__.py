# model/model.py is not present in this repo.
# Redirect all imports to custom_gpt_model.py at the repo root.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from custom_gpt_model import GPT, GPTConfig  # noqa: F401
