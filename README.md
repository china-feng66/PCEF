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

Existing timeline summarization and background summarization methods have increasingly
incorporated event associations and causal signals. However, most of them still emphasize tempo-
ral organization and factual aggregation, while rarely treating reader-oriented causal explanation
as an explicit summarization objective. Moreover, existing timeline summarization datasets gen-
erally lack causal explanation annotations, which limits the eﬀective evaluation of causal-aware
summaries.
To address these limitations, we introduce the task of Causal Explanation Summarization
(CES) and propose a Progressive Causal Explanation Framework (PCEF). PCEF contains three
progressively enhanced stages: Entity Structuring (ES), which extracts key event elements; His-
torical Association (HA), which retrieves potentially relevant historical events by integrating se-
mantic similarity, keyword overlap, and temporal decay; and Causal Summary Generation (CSG),
which incorporates explicit causal-chain information to explain how historical events may have
contributed to the current event. Counterfactual analysis is further introduced as an auxiliary soft
constraint to calibrate the strength of causal expressions and mitigate overconﬁdent causal claims.
To support evaluation, we construct two sets of causally enriched proxy reference summaries
using DeepSeek and GPT-4o, and combine dual-reference automatic evaluation with causal ex-
planation depth scoring. Experiments on four timeline summarization datasets show that PCEF
generally improves performance across models, datasets, and metrics. In particular, the ﬁnal
CSG stage achieves relative ROUGE-2 improvements of up to 53.5%, indicating that explicit
causal-chain information can enhance the structural organization, semantic alignment, and causal-
explanation orientation of news summaries.
