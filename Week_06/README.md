I used GPT-2 small from Week 3 to test 64 pairs of sentences. Changing one name moved the average logit difference from 3.58 to −3.56.

Run from the project root with Python 3.11.

uv sync --locked

uv pip install transformers==4.48.3 huggingface-hub==0.36.2 safetensors==0.8.0

.venv/bin/python -m Week_06.W06_Patching_Toolkit.study

.venv/bin/python -m Week_06.W06_Patching_Toolkit.paths

.venv/bin/python -m Week_06.W06_Patching_Toolkit.summarize

.venv/bin/python -m Week_06.W06_Patching_Toolkit.plot

.venv/bin/python -m pytest -q tests/test_w06_patching.py tests/test_w06_evidence.py
