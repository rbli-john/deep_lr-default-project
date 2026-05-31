import argparse

from datasets import Dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Upload a local JSON dataset file to the Hugging Face Hub."
    )
    parser.add_argument("--json_path", required=True, help="Path to the local JSON/JSONL file.")
    parser.add_argument("--output_name", required=True, help="Hub dataset repo id, e.g. user/name or name (this case will use the default user).")
    parser.add_argument("--split", default="train", help="Dataset split name to upload.")
    parser.add_argument("--private", action="store_true", help="Create the Hub dataset as private.")
    parser.add_argument("--token", default=None, help="Optional Hugging Face auth token. If None, will use the token saved locally.")
    return parser.parse_args()


if __name__ == "__main__":
    # DONE: read a huggingface dataset from a local json file and upload it to the Hugging Face Hub with a specified name.
    #  After uploading, print out the link to the uploaded dataset on Hugging Face Hub.
    args = parse_args()
    dataset = Dataset.from_json(args.json_path)
    dataset.push_to_hub(
        args.output_name,
        split=args.split,
        private=args.private,
        token=args.token,
    )
    print(f"https://huggingface.co/datasets/lirongbin/{args.output_name}")
