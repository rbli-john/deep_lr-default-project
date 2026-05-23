from pathlib import Path

from datasets import load_dataset

local_dataset = Path("data/countdown_tasks_3to4-dpo")
dataset_name = (
    str(local_dataset)
    if local_dataset.exists()
    else "asingh15/countdown_tasks_3to4-dpo"
)

ds = load_dataset(dataset_name)
print(ds)
