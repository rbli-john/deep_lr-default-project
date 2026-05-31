import os
import re
from pathlib import Path

from datasets import load_dataset

from evaluation.countdown import compute_score


ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>")


def _truncate_after_last_answer(examples, response_column):
    responses = examples[response_column]
    truncated_responses = []
    for response in responses:
        last_match = None
        for match in ANSWER_PATTERN.finditer(response):
            last_match = match
        truncated_responses.append(response[:last_match.end()] if last_match else response)
    return {response_column: truncated_responses}


def _has_perfect_score(example, response_column, ground_truth_column):
    response_str = example[response_column]
    target_dict = example[ground_truth_column]
    return compute_score(response_str, target_dict) == 1.0


if __name__ == "__main__":
    # original_dataset_name: str = 'asingh15/countdown_tasks_3to4-dpo'
    # response_column = 'response_ws'	
    original_dataset_name: str = 'Asap7772/cog_behav_all_strategies'
    response_column = 'completion'	
    ground_truth_column = 'ground_truth'
    dataset_split = 'train'
    # DONE: implement the following: 
    # Read the huggingface dataset of name specified by variable `original_dataset_name` using hugingface libraries. Say the read dataset is original_dataset.
    # Filter the original_dataset by the following way:
    # 1. For each row in the original_dataset:
    #  Read the response from the column specified by variable `response_column`. Say the read value is response_str.
    #  Read the target from the column specified by variable `ground_truth_column`. Say the read value is target_dict.
    #  Compute the score by calling the function `compute_score` defined in `evaluation/countdown.py` with response_str and target_dict as arguments. Say the computed score is score.
    #  The score should be in the set {0, 0.1, 1.0}. If the score is not equal to 1.0, filter out the row from the original_dataset.
    # 2. Saves the resulting filtered dataset to a local directory named `filtered_dataset` in json format. The saved json file should contain the same columns as the original_dataset.
    # 3. Also, print out the number of rows in the original_dataset and the number of rows in the filtered dataset after filtering, and the ratio of row_filtered dataset / row_original dataset. 
    original_dataset = load_dataset(original_dataset_name, split=dataset_split)
    num_proc = os.cpu_count() or 1

    original_rows = len(original_dataset)
    truncated_dataset = original_dataset.map(
        _truncate_after_last_answer,
        batched=True,
        fn_kwargs={"response_column": response_column},
        num_proc=num_proc,
    )
    filtered_dataset = truncated_dataset.filter(
        _has_perfect_score,
        fn_kwargs={
            "response_column": response_column,
            "ground_truth_column": ground_truth_column,
        },
        num_proc=num_proc,
    )
    filtered_rows = len(filtered_dataset)
    
    output_dir = Path(f"data/customized/filtered_{original_dataset_name.split('/')[-1]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered_dataset.to_json(output_dir / f"{dataset_split}.json")

    ratio = filtered_rows / original_rows if original_rows else 0
    print(f"Original rows: {original_rows}")
    print(f"Filtered rows: {filtered_rows}")
    print(f"Filtered/original ratio: {ratio:.6f}")
