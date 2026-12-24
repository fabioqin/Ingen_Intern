Run `uv sync --locked` to set up the project, `uv run pytest -q` for tests, and `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` to view tracked runs.

| Week | Experiment | Run |
|---|---|---|
| 1 | [PyTorch logistic regression](Week_01/W01_Repo_Skeleton/) | `uv run python -m safety_lens.experiment` |
| 2 | [MNIST](Week_02/W02_Foundations_MNIST.ipynb) and [intrusion detection](Week_02/W02_Intrusion_Classifier_Report.md) | `uv run python -m Week_02.W02_Foundations.mnist_experiment` and `uv run python -m Week_02.intrusion` |
| 3 | [GPT-2 small logit match](Week_03/W03_Logit_Match_Report.md) and [toy checkpoint](Week_03/W03_Model_Checkpoints/) | `uv run python -m Week_03.W03_MinGPT.train` |
| 4 | [Attention heads and logit lens](Week_04/W04_Head_Taxonomy.md) | [Run the study](Week_04/W04_Head_Taxonomy.md#reproduce) |
| 5 | [Induction heads and in-context learning](Week_05/W05_Replication_Report.docx) | [Reproduce the experiments](Week_05/README.md#reproduce) |
| 6 | [Indirect object identification](Week_06/W06_IOI_Replication.docx) | [Reproduce the patching experiments](Week_06/README.md#reproduce) |
