import requests
import time
import re
import logging
import pandas as pd
from tqdm import tqdm
from datasets import Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("multi_method_causal_score.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class MultiMethodCausalScoreJudge:
    def __init__(
        self,
        method_configs,
        output_csv_path,
        api_key,
        update_col="Update",
        background_col="Background",
        date_col="Date",
        api_base="YOUR_API_BASE_URL",
        model="YOUR_MODEL_NAME",
        max_tokens=10,
        temperature=0.0,
        sleep_time=0.5
    ):
        self.method_configs = method_configs
        self.output_csv_path = output_csv_path
        self.api_key = api_key
        self.update_col = update_col
        self.background_col = background_col
        self.date_col = date_col
        self.api_base = api_base
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.sleep_time = sleep_time

        self.datasets = {}
        for config in self.method_configs:
            method_name = config["method_name"]
            dataset_path = config["dataset_path"]
            ds = Dataset.load_from_disk(dataset_path)
            self.datasets[method_name] = ds
            logger.info(f"Loaded method: {method_name}, samples: {len(ds)}")

        self._check_dataset_lengths()
        self._check_columns()

    def _check_dataset_lengths(self):
        lengths = {name: len(ds) for name, ds in self.datasets.items()}
        logger.info(f"Dataset lengths: {lengths}")
        unique_lengths = set(lengths.values())
        if len(unique_lengths) != 1:
            raise ValueError(f"Dataset lengths differ across methods: {lengths}")
        self.num_samples = list(unique_lengths)[0]

    def _check_columns(self):
        for config in self.method_configs:
            method_name = config["method_name"]
            summary_col = config.get("summary_col", "new_summary")
            ds = self.datasets[method_name]
            sample = ds[0]
            logger.info(f"{method_name} dataset fields: {sample.keys()}")
            if summary_col not in sample:
                raise ValueError(f"{method_name} dataset missing summary field: {summary_col}")
            for col in [self.update_col, self.background_col]:
                if col not in sample:
                    logger.warning(f"{method_name} dataset missing field: {col}")

    def _safe_get(self, item, col, default=""):
        value = item.get(col, default)
        if value is None:
            return default
        return str(value)

    def _construct_multidim_score_prompt(self, date, update, background, generated_summary):
        prompt = f"""
You are an expert in news summarization and causal reasoning.

Your task is to evaluate a generated summary based on the given current event update and relevant background information.

Rate the summary on the **Causal Explanation Depth** dimension only. Give a score of 1 to 5 (integer only), where 1 = very poor, 5 = excellent.

[Source Information]
Current Event Update (Date: {date}):
{update}

Relevant Background Information:
{background}

[Generated Summary]
{generated_summary}

[Evaluation Dimension]

Causal Explanation Depth (1-5):
   - Does the summary explain WHY the current event happened, rather than just listing what happened?
   - Does it trace causal links from historical background events to the current event, using explicit causal language (e.g., "because", "due to", "led to", "as a result of")?
   - Does it include insightful counterfactual reasoning where appropriate? (e.g., "If the earlier event had not occurred, the current event might not have unfolded in this way.")
   - A high score requires clear, specific causal mechanisms, not vague statements like "the background is relevant to the current event".

[Output Format]
Return ONLY a single integer from 1 to 5, representing the Causal Explanation Depth score.

Do NOT provide any explanation or additional text.
"""
        return prompt.strip()

    def _call_api(self, prompt):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}]
        }
        try:
            response = requests.post(self.api_base, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text
        except requests.exceptions.HTTPError as e:
            error_msg = f"HTTP error {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            return f"JUDGE_FAILED: {error_msg[:200]}"
        except Exception as e:
            logger.error(f"API call exception: {str(e)}")
            return f"JUDGE_FAILED: {str(e)[:200]}"

    def _parse_multidim_scores(self, raw_output):
        if raw_output is None or raw_output.startswith("JUDGE_FAILED"):
            return None
        text = str(raw_output).strip()
        match = re.search(r'\b[1-5]\b', text)
        if match:
            return int(match.group())
        return None

    def judge_one_summary(self, date, update, background, generated_summary):
        prompt = self._construct_multidim_score_prompt(date, update, background, generated_summary)
        raw_output = self._call_api(prompt)
        causal_score = self._parse_multidim_scores(raw_output)
        return causal_score, raw_output

    def judge_one_method_one_sample(self, idx, config):
        method_name = config["method_name"]
        summary_col = config.get("summary_col", "new_summary")
        ds = self.datasets[method_name]
        item = ds[idx]
        date = self._safe_get(item, self.date_col, "Unknown Date")
        update = self._safe_get(item, self.update_col, "")
        background = self._safe_get(item, self.background_col, "")
        generated_summary = self._safe_get(item, summary_col, "")

        causal_score, raw_output = self.judge_one_summary(date, update, background, generated_summary)

        result = {
            "idx": idx,
            "date": date,
            "method": method_name,
            "causal_depth_score": causal_score,
            "generated_summary": generated_summary,
            "update": update,
            "background": background,
            "raw_judge_output": raw_output
        }
        return result

    def run_judging(self, start_idx=0, end_idx=None, save_every=100):
        if end_idx is None:
            end_idx = self.num_samples
        results = []
        counter = 0

        for idx in tqdm(range(start_idx, end_idx), desc="Causal Depth Scoring"):
            for config in self.method_configs:
                method_name = config["method_name"]
                try:
                    result = self.judge_one_method_one_sample(idx, config)
                    results.append(result)
                    counter += 1
                    print(f"idx={idx} | method={method_name} | causal_score={result['causal_depth_score']}")
                    if self.sleep_time > 0:
                        time.sleep(self.sleep_time)
                    if counter % save_every == 0:
                        temp_df = pd.DataFrame(results)
                        temp_path = self.output_csv_path.replace(".csv", f"_partial_{idx}_{counter}.csv")
                        temp_df.to_csv(temp_path, index=False, encoding="utf-8-sig")
                        logger.info(f"Saved partial results: {temp_path}")
                except Exception as e:
                    logger.error(f"Sample {idx}, method {method_name} judge exception: {str(e)}")
                    results.append({
                        "idx": idx,
                        "method": method_name,
                        "causal_depth_score": None,
                        "error": str(e)
                    })

        df = pd.DataFrame(results)
        df.to_csv(self.output_csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"Final results saved to: {self.output_csv_path}")

        self.print_summary(df)
        self.print_total_scores(df)
        return df

    def print_summary(self, df):
        print("\n========== Multi-Method Causal Score Statistics ==========")
        print(f"Total score records: {len(df)}")

        valid_df = df.dropna(subset=["causal_depth_score"]).copy()
        if len(valid_df) == 0:
            print("No valid scores.")
            print("==========================================================\n")
            return

        valid_df["causal_depth_score"] = valid_df["causal_depth_score"].astype(int)
        print(f"Valid score records: {len(valid_df)}")

        print("\nAverage scores by method:")
        mean_scores = (
            valid_df.groupby("method")["causal_depth_score"]
            .agg(["count", "mean", "std", "median"])
            .sort_values("mean", ascending=False)
        )
        print(mean_scores)

        print("\nScore distribution by method:")
        distribution = pd.crosstab(valid_df["method"], valid_df["causal_depth_score"])
        print(distribution)

        print("==========================================================\n")

    def print_total_scores(self, df=None):
        if df is None:
            try:
                df = pd.read_csv(self.output_csv_path, encoding="utf-8-sig")
            except Exception as e:
                print(f"Failed to read results file: {e}")
                return

        print("\n========== Multi-Method Causal Score Total Statistics ==========")
        print(f"Total score records: {len(df)}")

        valid_df = df.dropna(subset=["causal_depth_score"]).copy()
        if len(valid_df) == 0:
            print("No valid scores.")
            print("=================================================================\n")
            return

        valid_df["causal_depth_score"] = valid_df["causal_depth_score"].astype(int)

        print("\nTotal scores by method (sum):")
        total_scores = (
            valid_df
            .groupby("method")["causal_depth_score"]
            .agg(["count", "sum", "mean", "std", "median"])
            .sort_values("sum", ascending=False)
        )
        total_scores = total_scores.rename(columns={
            "count": "Samples",
            "sum": "Total Score",
            "mean": "Mean Score",
            "std": "Std Dev",
            "median": "Median"
        })
        print(total_scores)

        print("\nMaximum possible total score by method (if all were 5):")
        for method_name, group in valid_df.groupby("method"):
            max_possible = len(group) * 5
            actual_total = group["causal_depth_score"].sum()
            percentage = (actual_total / max_possible * 100) if max_possible > 0 else 0
            print(f"  {method_name}: {actual_total} / {max_possible} ({percentage:.1f}%)")

        print("=================================================================\n")
        return total_scores


if __name__ == "__main__":
    method_configs = [
        {
            "method_name": "method_1",
            "dataset_path": "path/to/dataset_1",
            "summary_col": "new_summary"
        },
        {
            "method_name": "method_2",
            "dataset_path": "path/to/dataset_2",
            "summary_col": "new_summary"
        },
        {
            "method_name": "method_3",
            "dataset_path": "path/to/dataset_3",
            "summary_col": "new_summary"
        },
    ]

    judge = MultiMethodCausalScoreJudge(
        method_configs=method_configs,
        output_csv_path="causal_scores.csv",
        api_key="your-api-key-here",
        update_col="Update",
        background_col="Background",
        date_col="Date",
        sleep_time=0.5
    )

    results_df = judge.run_judging(start_idx=0, end_idx=None)
