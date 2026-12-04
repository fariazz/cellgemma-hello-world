# CellGemma hello world

Predict the RNA response of one A549 lung cell to Panobinostat at 0.5 µM. Start with [the commented Python script](predict.py). It sends [one prepared prompt](prompt.txt) to CellGemma and prints a short sample of ranked, signed genes.

## Run on an NVIDIA GPU

From this directory, with Python 3.12 and `uv` installed, run:

```bash
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python predict.py
```

On later runs, just use the last command. The first run downloads about 15.5 GB of model weights into the Hugging Face cache. The script quantizes the linear layers to 4 bits as it loads the model on the GPU.

## Read the input and output

The prompt uses Google's bundled Tahoe A549 control cell 0. The `Source:` line lists its 1,000 highest-ranked positively expressed genes. For the `Mean Global prediction:` line, add Tahoe's mean change to each gene's starting expression, clip at zero, then rank again. Both lists are already in the text file so you can read the complete model input. [Google's inference walkthrough](https://gemma.ai/models/cellgemma/inference/) · [Source data and checkpoint](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76)

Read `+GENE` as higher than the average-treatment prediction and `-GENE` as lower. The 50-token limit keeps this first run short and can cut off the last entry. Stage 1 ends at this ranked list.

The first six entries from the local 4-bit run were `+HSPA5 -SMAD3 +HSP90AA1 -MDM2 +HSP90B1 -CA12`.
