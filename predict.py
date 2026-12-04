"""One CellGemma prediction: Panobinostat on an A549 lung cell."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"  # Same release as the prompt data.

# 1. Read the example. Source ranks the untreated cell's genes. Mean Global
# prediction ranks them after adding the average treatment effect for this dataset.
prompt = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8").rstrip()

# 2. Use CellGemma's own tokenizer so it recognizes gene symbols.
# The turn markers and the space after Target: match Google's training format.
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
turn = f"<bos><|turn>user\n{prompt} <turn|>\n<|turn>model\n"
inputs = tokenizer(turn, return_tensors="pt", add_special_tokens=False).to("cuda")

# 3. Load the model onto the GPU. Linear-layer weights use 4 bits to save
# memory, while the calculations on those weights use bfloat16.
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    revision=REVISION,
    device_map={"": 0},
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
    ),
).eval()

# 4. Generate a short sample. The model returns the prompt followed by its
# answer, so slice off the input tokens before printing the signed gene list.
torch.manual_seed(42)
with torch.inference_mode():
    tokens = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")],
    )
# A plus or minus is relative to the average-treatment prediction.
answer = tokens[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True).strip())
