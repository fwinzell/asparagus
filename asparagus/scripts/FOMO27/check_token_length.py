import sys
from pathlib import Path
from transformers import AutoTokenizer
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("file", help="Path to the input file")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(
    "/Users/filipwinzell/Python/P1/huggingface/models/Qwen3.5-2B",
    local_files_only=True,
)
report = Path(args.file).read_text(encoding="utf-8").strip()
tokens = tokenizer.encode(report, add_special_tokens=False)
print(len(tokens) + int(tokenizer.eos_token_id is not None))
