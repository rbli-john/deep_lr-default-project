
import os
import random

from datasets import load_dataset


if __name__ == "__main__":
    dataset_name = 'lirongbin/filtered_countdown_tasks_3to4-dpo'
    num_examples_picked = 2
    out_file = f'data/customized/picked_CoT_prompt_{num_examples_picked}.txt'
    # DONE: implement the following:
    # Read the huggingface dataset (train split) of name specified by variable `dataset_name` using hugingface libraries. Say the read dataset is dataset_a.
    # Randomly pick the num_examples_picked rows from dataset_a. Create a long string using the picked rows as followw:
    # 1. For each picked row, say `row`, generates a python f-string, say one_example, where one_example = f"<EXAMPLE>:\nUser: Using the numbers {row['numbers']}, create an equation that equals row['target']. You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.Assistant: Let me solve this step by step. row['response_ws']"
    # 2. Concatenate the generated one_example for all picked rows into a long string, say final_str, with two newlines ("\n\n") as separator between any two one_example's. 
    # 3. Append another "<EXAMPLE>:\n" into the end of final_str.
    # 4. Write final_str to a text file named by variable out_file.
    dataset_a = load_dataset(dataset_name, split="train")
    picked_indices = random.sample(range(len(dataset_a)), num_examples_picked)
    picked_rows = dataset_a.select(picked_indices)

    examples = [
        (
            f"<EXAMPLE>:\n"
            f"User: Using the numbers {row['numbers']}, create an equation that equals {row['target']}. "
            f"You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
            f"Show your work in <think> </think> tags. And return the final answer in <answer> </answer> tags, "
            f"for example <answer> (1 + 2) / 3 </answer>.\n"
            f"Assistant: Let me solve this step by step. {row['response_ws']}\n"
        )
        for row in picked_rows
    ]
    final_str = "\n\n".join(examples) + "\n\n<EXAMPLE>:\n"

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        f.write(final_str)
