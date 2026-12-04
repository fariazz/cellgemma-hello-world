"""One CellGemma prediction: Panobinostat on an A549 lung cell."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"  # Same release as the prompt data.

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# %% Stage 1 — Predict ranked gene changes with CellGemma (GPU)
# ============================================================================

def ranked_genes(genes, expression):
    """Format the top 1,000 positively expressed genes for the model."""
    order = np.argsort(expression)[::-1]
    top = order[expression[order] > 0][:1000]
    return " ".join(genes[i] for i in top)


# 1. Load measured RNA for one untreated cell and the average treatment shift.
# Match values by gene name so both arrays describe genes in the same order.
control_by_gene = json.loads((DATA / "control_a549.json").read_text())
shift_by_gene = json.loads((DATA / "mean_delta_global.json").read_text())
genes = list(control_by_gene)
control = np.array([control_by_gene[g] for g in genes], dtype=np.float32)
mean_shift = np.array([shift_by_gene[g] for g in genes], dtype=np.float32)
baseline = np.maximum(0, control + mean_shift)

# Fill the two ranked lists in the prompt. Keep the numbers for Stage 2.
template = (HERE / "prompt.txt").read_text(encoding="utf-8").rstrip()
prompt = template.format(source=ranked_genes(genes, control),
                         mean_global=ranked_genes(genes, baseline))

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
response = tokenizer.decode(answer, skip_special_tokens=True).strip()
print("Stage 1 · ranked residual genes", flush=True)
print(response, flush=True)


# %% Stage 2 — Decode the signed gene list into expression estimates (CPU)
# ============================================================================

class ExpressionDecoder(nn.Module):
    """The small feed-forward network used to train the released decoder weights."""

    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        width = input_dim + 1  # The extra input is this gene's mean-global expression.
        self.bn0 = nn.BatchNorm1d(width)
        layers = [self.bn0]
        for hidden in hidden_dims:
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, features, baseline):
        baseline = baseline.reshape(-1, 1)
        delta = self.mlp(torch.cat([features, baseline], dim=1))
        # Google's trained decoder uses this smooth limit on negative corrections.
        eps = 1e-6
        scale = baseline - torch.where(delta >= 0, eps, -eps)
        negative_delta = scale * (torch.exp((delta / scale).clamp(max=88.0)) - 1)
        return (torch.where(delta > 0, delta, negative_delta) + eps).flatten()


@torch.inference_mode()
def decode_expression(response, genes, baseline, model_id, revision):
    """Return predicted expression for every gene and indices of recognized tokens."""
    gene_index = {name: i for i, name in enumerate(genes)}
    signed_genes = [(token[0], gene_index[token[1:].upper()]) for token in response.split()
                    if token.startswith(("+", "-")) and token[1:].upper() in gene_index]
    predicted = baseline.copy()
    if not signed_genes:
        return predicted, []

    # Rank separately within each direction. The last eight inputs identify
    # the mean-global task used to make this prompt.
    up = [i for sign, i in signed_genes if sign == "+"]
    down = [i for sign, i in signed_genes if sign == "-"]
    features = []
    for direction, indices in [(1, up), (0, down)]:
        for rank in range(len(indices)):
            features.append([direction, rank, len(up), len(down)] + [0] * 7 + [1])

    # Fetch only the Tahoe network configuration and weights (cached after first use).
    folder = "decoders/tahoe"
    config_path = hf_hub_download(model_id, f"{folder}/config.json", revision=revision)
    weights_path = hf_hub_download(model_id, f"{folder}/model.safetensors", revision=revision)
    config = json.loads(Path(config_path).read_text())
    decoder = ExpressionDecoder(config["input_dim"], config["hidden_dims"]).eval()
    decoder.load_state_dict(load_file(weights_path, device="cpu"))

    indices = up + down
    corrections = decoder(torch.tensor(features, dtype=torch.float32),
                          torch.from_numpy(baseline[indices]))
    predicted[indices] = baseline[indices] + corrections.numpy()
    return predicted, [i for _, i in signed_genes]


# 5. The Tahoe decoder runs on the CPU. Compare its predicted expression to
# the untreated cell to get the predicted change on the log-expression scale.
predicted, emitted = decode_expression(response, genes, baseline, MODEL, REVISION)
change = predicted - control
print("\nStage 2 · first six recognized genes in generation order")
print(f"{'gene':12} {'untreated':>10} {'mean global':>12} {'predicted':>10} {'change':>10}")
for i in emitted[:6]:
    print(f"{genes[i]:12} {control[i]:10.3f} {baseline[i]:12.3f} {predicted[i]:10.3f} {change[i]:+10.3f}")

# Genes absent from the short response retain the mean-global estimate.
output = HERE / "prediction.csv"
emitted_set = set(emitted)
with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["gene", "untreated", "mean_global", "stage1_emitted", "predicted", "change_vs_untreated"])
    for i, gene in enumerate(genes):
        writer.writerow([gene, control[i], baseline[i], i in emitted_set, predicted[i], change[i]])
print(f"Saved {len(genes):,} genes to {output.name}.")
