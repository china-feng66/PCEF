import requests
import time
import pandas as pd
from datasets import Dataset, load_dataset
from tqdm import tqdm
import logging
import datetime
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("time_generation_process.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TimeLineGenerator:
    def __init__(self, dataset_path, api_key, api_base="YOUR_API_BASE_URL"):
        self.dataset = load_dataset('csv', data_files=dataset_path, sep='\t')['train']
        self.api_key = api_key
        self.api_base = api_base
        logger.info(f"Dataset loaded successfully, samples: {len(self.dataset)}")
        self._check_data_format()

    def _check_data_format(self):
        if len(self.dataset) == 0:
            raise ValueError("Dataset is empty, please check file path and format")

        sample = self.dataset[0]
        logger.info(f"Sample structure: {sample.keys()}")

        required_fields = ['Update', 'Background']
        missing_fields = [f for f in required_fields if f not in sample]
        if missing_fields:
            logger.warning(f"Dataset missing required fields: {missing_fields}")

        if 'reasoning_chain' in sample:
            reasoning = sample['reasoning_chain']
            logger.info(f"Reasoning chain type: {type(reasoning)}")
            if isinstance(reasoning, str):
                logger.info(f"Reasoning chain first 100 chars: {reasoning[:100]}...")
            else:
                try:
                    logger.info(f"Reasoning chain first element type: {type(reasoning[0])}")
                    if isinstance(reasoning[0], dict):
                        logger.info(f"Reasoning chain dict keys: {reasoning[0].keys()}")
                except:
                    logger.warning("Reasoning chain format not recognized")

    def _call_api(self, prompt):
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": "YOUR_MODEL_NAME",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1024
        }

        retry_count = 3
        for i in range(retry_count):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                result = response.json()["choices"][0]["message"]["content"].strip()
                logger.info(f"API call successful, result length: {len(result)}")
                return result
            except requests.exceptions.HTTPError as e:
                error_msg = f"HTTP error {e.response.status_code}: {e.response.text[:100]}"
                logger.error(f"API call failed (retry {i+1}/{retry_count}): {error_msg}")
                if i == retry_count - 1:
                    return f"Generation failed: API error - {error_msg}"
            except Exception as e:
                error_msg = str(e)[:100]
                logger.error(f"API call exception (retry {i+1}/{retry_count}): {error_msg}")
                if i == retry_count - 1:
                    return f"Generation failed: unknown error - {error_msg}"
            time.sleep(2 ** i)

    def _construct_prompt(self, item):
        update = str(item.get("Update", "No update information"))
        background = str(item.get("Background", "No background information"))

        try:
            date_str_from_data = item.get("Date", "")
            date_str_clean = date_str_from_data.strip('[]')
            if not date_str_clean:
                date = datetime.datetime.now()
            else:
                date = datetime.datetime.strptime(date_str_clean, "%Y-%m-%d")
            date_str = date.strftime("%Y-%m-%d")
        except Exception as e:
            date_str = datetime.datetime.now().strftime("%Y-%m-%d")
            logger.warning(f"Could not parse date {item.get('Date')}, using current date: {date_str}, error: {str(e)}")

        prompt = f"""
You are a professional news editor and fact-checker. Based on the following event information, write a high-quality golden reference summary.

[Source Information]
Current Event Update:
{update}

Relevant Background Information:
{background}

[Summary Requirements]
1. **Clear Causality**: Explicitly demonstrate how background events led to the current event.
2. **Comprehensive Information**: Cover all key factual elements (5W1H: Who, What, When, Where, Why, How).
3. **Coherent Narrative**: Organize information in chronological or logical order.
4. **Objectivity and Accuracy**: Strictly base on the provided information without adding extra content.
5. **Concise and Professional Language**: Express in concise, professional terms.

Please generate a concise reference summary that helps readers understand the causes and origins of the event.
"""
        return prompt.strip()

    def generate_summaries(self):
        total = len(self.dataset)
        summaries = []

        for i in tqdm(range(total), desc="Generating summaries"):
            try:
                item = self.dataset[i]
                prompt = self._construct_prompt(item)
                summary = self._call_api(prompt)

                print(f"\n===== Sample {i+1}/{total} result =====")
                print(summary)
                print("=====================================\n")

                summaries.append(summary)
                time.sleep(1)
            except Exception as e:
                error_msg = str(e)[:50]
                logger.error(f"Sample {i} processing exception: {error_msg}")
                print(f"\nSample {i+1} processing failed: {error_msg}\n")
                summaries.append(f"Generation failed: processing exception - {error_msg}")

        return summaries

    def save_results(self, output_path):
        summaries = self.generate_summaries()

        success_count = sum(1 for r in summaries if 'Generation failed' not in str(r))
        logger.info(f"Batch processing complete, success: {success_count}/{len(self.dataset)}")

        try:
            if "new_summary" in self.dataset.features:
                dataset = self.dataset.remove_column("new_summary")
            else:
                dataset = self.dataset
            dataset = dataset.add_column("new_summary", summaries)
            dataset.save_to_disk(output_path)
            logger.info(f"Saved to {output_path}")

            print(f"\n=== Processing Summary ===")
            print(f"Total samples: {len(dataset)}")
            print(f"Successfully generated: {success_count}")
            print(f"Failed: {len(dataset) - success_count}")
        except Exception as e:
            logger.error(f"Failed to save results: {str(e)}")
            df = dataset.to_pandas()
            df['new_summary'] = summaries
            df.to_csv("backup_results.csv", index=False, sep='\t')
            logger.info("Saved backup results to backup_results.csv")


if __name__ == "__main__":
    try:
        generator = TimeLineGenerator(
            dataset_path="path/to/dataset.tsv",
            api_key="your-api-key-here"
        )
        generator.save_results(
            output_path="path/to/output"
        )
    except Exception as e:
        logger.critical(f"Program terminated: {str(e)}", exc_info=True)
        print(f"Execution error: {str(e)}")
