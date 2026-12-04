"""Tahoe expression reconstruction, following Google's CellGemma inference notebook."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn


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
