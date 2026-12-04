# CellGemma hello world

This is a learning project based on [Google’s official CellGemma inference notebook](https://colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb). It walks through one example so you can see how a cell’s RNA measurements become a model prediction.

Predict the RNA response of one untreated A549 lung cell to Panobinostat at 0.5 µM. Follow [predict.py](predict.py) from the two input files through the signed gene list (Stage 1) to numerical expression estimates (Stage 2).

## Run the example

From this directory, run the following command with the existing virtual environment.

```bash
.venv/bin/python predict.py
```

For a fresh setup on Linux with an NVIDIA GPU, Python 3.12 and `uv`, create the environment first.

```bash
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Stage 1 uses the 4-bit GPU setup. On first use it downloads about 15.5 GB of original model weights and quantizes the linear layers during loading. Stage 2 uses a separate Tahoe decoder from the same pinned release. Its weights are 12,100 bytes and its configuration is 68 bytes. Both are cached automatically. The Stage 2 section of the script runs on the CPU. [Google’s Tahoe decoder files](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76/decoders/tahoe)

## Follow one gene through the example

1. Look up `HSPA5` in [control_a549.json](data/control_a549.json). Its value is the starting normalized RNA expression for that gene. This file contains all 19,720 gene values for Tahoe A549 control cell 0 (ID `95_006_105-lib_1873`), extracted from Google’s sample and keyed by gene symbol for readability. [Original control data](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/controls_sample.json)
2. Look up the same gene in [mean_delta_global.json](data/mean_delta_global.json). This is Google’s Tahoe reference file. Add the shift to the untreated value and clip at zero to get the mean-global estimate. Python does this for every gene. [Original mean shifts](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/decoders/tahoe/mean_delta_global.json)
3. For Stage 1, Python ranks the untreated values and the mean-global estimates independently and fills the two placeholders in [prompt.txt](prompt.txt). CellGemma sees up to 1,000 genes in each list and the proposed drug. Read a generated `+HSPA5` as a positive correction relative to the mean-global estimate.
4. For Stage 2, the decoder uses each emitted gene’s direction, rank, list lengths and numerical baseline to estimate its correction. Add the correction to the mean-global estimate to get `predicted`. Subtract `untreated` from that value to get `change_vs_untreated` on the notebook’s log-expression scale. [Google’s inference walkthrough](https://gemma.ai/models/cellgemma/inference/)

In the local demo, HSPA5 started at 0.450. The mean-global estimate was 0.411, Stage 1 emitted `+HSPA5`, and Stage 2 predicted 0.519. That gives a change of +0.069 relative to the untreated cell.

The script prints the first six recognized genes and writes one row per gene to `prediction.csv`. The 50-token limit makes this a short demo. For a gene absent from the response, `stage1_emitted` is false and its prediction equals the mean-global estimate. Even for emitted genes, truncating the list can affect the estimated correction because the decoder uses list lengths as inputs. Google’s full-length example allows up to 8,192 new tokens. [Generation settings](https://gemma.ai/models/cellgemma/inference/)
