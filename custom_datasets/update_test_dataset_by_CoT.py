

from datasets import load_dataset


if __name__ == "__main__":
    original_dataset_name = 'asingh15/countdown_tasks_3to4'
    cot_prompt_file = 'data/customized/picked_CoT_prompt_2.txt'
    out_dataset_name = 'lirongbin/updated_countdown_tasks_3to4_with_CoT_example2'

    # DONE: implement the following:
    # Read the huggingface dataset (just test split) of name specified by variable `original_dataset_name` using hugingface libraries. Say the read dataset is original_dataset.
    # Read the CoT prompt from the text file specified by variable `cot_prompt_file`. Say the read CoT prompt is cot_prompt_str.
    # For each row, say `row` of original_dataset, update the row['prompt'] as follows:
    #   1. Find the first and the unique occurance of string "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer."
    #   2. Insert the cot_prompt_str immediately after the found string in row['prompt'].
    # Upload the updated dataset to Hugging Face Hub with the name specified by variable `out_dataset_name`, still test split.
    # After uploading, print out the link to the uploaded dataset on Hugging Face Hub.
    original_dataset = load_dataset(original_dataset_name, split='test')

    with open(cot_prompt_file, 'r') as f:
        cot_prompt_str = f.read()

    marker = "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\n"

    def add_cot_prompt(batch):
        updated_prompts = []
        for prompt in batch['prompt']:
            before, found, after = prompt.partition(marker)
            if not found or marker in after:
                raise ValueError(f'Expected exactly one occurrence of marker in prompt: {prompt!r}')
            updated_prompts.append(before + found + '\n\n' + cot_prompt_str + after)
        return {'prompt': updated_prompts}

    updated_dataset = original_dataset.map(add_cot_prompt, batched=True)
    updated_dataset.push_to_hub(out_dataset_name, split='test')
    print(f'https://huggingface.co/datasets/{out_dataset_name}')
