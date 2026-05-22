from evaluate import load
from datasets import Dataset
import csv
import os

rouge = load("rouge")

processed_dataset = Dataset.load_from_disk("path/to/processed_dataset")
reference_dataset = Dataset.load_from_disk("path/to/reference_dataset")

assert len(processed_dataset) == len(reference_dataset), "Dataset sample counts do not match"

generated_summaries = processed_dataset["new_summary"]
reference_summaries = reference_dataset["new_summary"]

valid_pairs = [
    (gen, ref)
    for gen, ref in zip(generated_summaries, reference_summaries)

]

if len(valid_pairs) < len(generated_summaries):
    print(f"Note: filtered {len(generated_summaries) - len(valid_pairs)} invalid samples (empty or generation failed)")

filtered_gens, filtered_refs = zip(*valid_pairs) if valid_pairs else ([], [])

results = rouge.compute(
    predictions=filtered_gens,
    references=filtered_refs,
    use_stemmer=True
)

print("ROUGE-1 Scores:")
print(f"  Precision: {results.get('rouge1', results.get('rouge-1', 0))}")
print(f"  Recall: {results.get('rouge1', results.get('rouge-1', 0))}")
print(f"  F1: {results.get('rouge1', results.get('rouge-1', 0))}")

print("ROUGE-2 Scores:")
print(f"  Precision: {results.get('rouge2', results.get('rouge-2', 0))}")
print(f"  Recall: {results.get('rouge2', results.get('rouge-2', 0))}")
print(f"  F1: {results.get('rouge2', results.get('rouge-2', 0))}")

print("ROUGE-L Scores:")
print(f"  Precision: {results.get('rougeL', results.get('rouge-l', 0))}")
print(f"  Recall: {results.get('rougeL', results.get('rouge-l', 0))}")
print(f"  F1: {results.get('rougeL', results.get('rouge-l', 0))}")

import torch
import logging
import os
import shutil
from datasets import load_from_disk
from bert_score import score

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BERTScoreCalculator:
    def __init__(self, pred_dataset_path, ref_dataset_path):
        self.pred_dataset = self._load_dataset(pred_dataset_path)
        self.ref_dataset = self._load_dataset(ref_dataset_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.preprocess_data()

    def _load_dataset(self, dataset_path):
        return load_from_disk(dataset_path)

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        if "Generation failed" in text:
            return ""
        return text.strip()

    def preprocess_data(self):
        self.pred_dataset = self.pred_dataset.map(
            lambda x: {'pred_summary': self.clean_text(x['new_summary'])}
        )
        self.ref_dataset = self.ref_dataset.map(
            lambda x: {'ref_summary': self.clean_text(x['new_summary'])}
        )

        pred_summaries = [x['pred_summary'] for x in self.pred_dataset if x['pred_summary']]
        ref_summaries = [x['ref_summary'] for x in self.ref_dataset if x['ref_summary']]

        min_length = min(len(pred_summaries), len(ref_summaries))
        self.pred_summaries = pred_summaries[:min_length]
        self.ref_summaries = ref_summaries[:min_length]

        logger.info(f"Preprocessing complete, valid samples: {min_length}")
        if min_length == 0:
            raise ValueError("No valid samples for BERTScore computation, please check new_summary field")

    def compute_bert_score(self):
        logger.info(f"Computing BERTScore on {self.device} (samples: {len(self.pred_summaries)})")

        P, R, F1 = score(
            self.pred_summaries,
            self.ref_summaries,
            lang="en",
            model_type="bert-base-uncased",
            device=self.device,
            batch_size=4 if self.device.type == "cuda" else 1,
            verbose=False
        )

        return {
            "mean_precision": round(P.mean().item(), 6),
            "mean_recall": round(R.mean().item(), 6),
            "mean_f1": round(F1.mean().item(), 6),
            "per_sample": {
                "precision": [round(p.item(), 6) for p in P],
                "recall": [round(r.item(), 6) for r in R],
                "f1": [round(f.item(), 6) for f in F1]
            }
        }


if __name__ == "__main__":
    try:
        pred_path = "path/to/predictions_dataset"
        ref_path = "path/to/reference_dataset"

        bert_calculator = BERTScoreCalculator(pred_path, ref_path)
        results = bert_calculator.compute_bert_score()

        print("BERTScore Results:")
        print(f"Mean Precision: {results['mean_precision']}")
        print(f"Mean Recall: {results['mean_recall']}")
        print(f"Mean F1: {results['mean_f1']}")
    except Exception as e:
        logger.error(f"Computation failed: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
