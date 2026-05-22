# PCEF: Progressive Causal Event Framework

## Execution Pipeline

The scripts should be executed in the following order:

```
1. pcef.ipynb          → Data preprocessing, event association, reasoning chain generation, and summary generation
2. reference.py        → Generate reference summaries via LLM
3. baseline.py         → Generate baseline summaries using various strategies
4. evaluate.py         → Compute ROUGE and BERTScore metrics for evaluation
5. claude.py           → Judge causal explanation depth across different methods
```

## Pipeline Overview

| Step | Script | Description |
|------|--------|-------------|
| 1 | `pcef.ipynb` | Full pipeline: data cleaning, entity extraction, event element extraction, historical event association (BERTScore-based), causal reasoning chain generation, and entity-focused summary generation at multiple levels |
| 2 | `reference.py` | Generate golden reference summaries from raw event data (Update + Background) using an LLM |
| 3 | `baseline.py` | Generate summaries using 7 baseline strategies (entity/element only, CoT, random/recent/retrieved history, etc.) |
| 4 | `evaluate.py` | Compute ROUGE-1/2/L and BERTScore metrics between generated and reference summaries |
| 5 | `claude.py` | Multi-method causal explanation depth scoring (1-5 scale) using an LLM judge |

## Setup

Install dependencies:

```bash
pip install datasets evaluate bert-score rouge_score scikit-learn pandas tqdm requests spacy torch
python -m spacy download en_core_web_sm
```

Set your API credentials before running:

```python
api_key = "your-api-key-here"
api_base = "YOUR_API_BASE_URL"
model = "YOUR_MODEL_NAME"
```
# PCEF
