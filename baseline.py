import requests
import time
import pandas as pd
from datasets import Dataset
from tqdm import tqdm
import logging
import datetime
import json
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("baseline_generation_process.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class BaselineSummaryGenerator:
    def __init__(
        self,
        dataset_path,
        api_key,
        baseline_type,
        api_base="YOUR_API_BASE_URL",
        model="YOUR_MODEL_NAME",
        history_k=3,
        random_seed=42,
        max_tokens=1024,
        temperature=0.3
    ):
        """
        baseline_type options:
        1. update_entity_element
        2. update_entity_element_cot
        3. random_history_entity
        4. recent_history_entity
        5. retrieved_history_entity
        6. retrieved_history_entity_cot
        7. structured_full_background
        """

        self.dataset = Dataset.load_from_disk(dataset_path)
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.baseline_type = baseline_type
        self.history_k = history_k
        self.random_seed = random_seed
        self.max_tokens = max_tokens
        self.temperature = temperature

        logger.info(f"Dataset loaded successfully, samples: {len(self.dataset)}")
        logger.info(f"Current baseline type: {self.baseline_type}")

        self._check_data_format()

    def _check_data_format(self):
        sample = self.dataset[0]
        logger.info(f"Sample structure: {sample.keys()}")

        if "Update" not in sample:
            raise ValueError("Dataset missing 'Update' field. Please check data format.")

        if "Update_Entities" not in sample:
            logger.warning("Dataset missing 'Update_Entities' field, will use empty value")

        if "Event_Elements" not in sample:
            logger.warning("Dataset missing 'Event_Elements' field, will use empty value")

        if "Background_Entities" not in sample:
            logger.warning("Dataset missing 'Background_Entities' field, will use empty value")

        if "historical_associations" not in sample:
            logger.warning("Dataset missing 'historical_associations' field, Retrieved History will be unavailable")

        logger.info(f"Update preview: {str(sample.get('Update', ''))[:200]}")

        if "Date" in sample:
            logger.info(f"Date preview: {sample.get('Date')}")

    def _format_date(self, value):
        if value is None:
            return "Unknown Date"

        if isinstance(value, datetime.datetime) or isinstance(value, datetime.date):
            return value.strftime("%Y-%m-%d")

        return str(value)

    def _format_entities(self, entities):
        if not entities:
            return "No entities extracted"

        if isinstance(entities, str):
            return entities

        if isinstance(entities, list):
            formatted = []
            for ent in entities:
                if isinstance(ent, tuple) and len(ent) >= 2:
                    formatted.append(f"{ent[0]} ({ent[1]})")
                elif isinstance(ent, list) and len(ent) >= 2:
                    formatted.append(f"{ent[0]} ({ent[1]})")
                else:
                    formatted.append(str(ent))
            return ", ".join(formatted) if formatted else "No entities extracted"

        return str(entities)

    def _format_event_elements(self, event_elements):
        if not event_elements:
            return "No event elements extracted"

        if isinstance(event_elements, str):
            return event_elements

        if isinstance(event_elements, dict):
            formatted = []

            if event_elements.get("time"):
                formatted.append(f"Time: {event_elements['time']}")

            if event_elements.get("subjects"):
                subjects_str = ", ".join(event_elements["subjects"]) if isinstance(event_elements["subjects"], list) else str(event_elements["subjects"])
                formatted.append(f"Subjects: {subjects_str}")

            if event_elements.get("actions"):
                actions_str = ", ".join(event_elements["actions"]) if isinstance(event_elements["actions"], list) else str(event_elements["actions"])
                formatted.append(f"Actions: {actions_str}")

            if event_elements.get("objects"):
                objects_str = ", ".join(event_elements["objects"]) if isinstance(event_elements["objects"], list) else str(event_elements["objects"])
                formatted.append(f"Objects: {objects_str}")

            if event_elements.get("results"):
                results_str = ", ".join(event_elements["results"]) if isinstance(event_elements["results"], list) else str(event_elements["results"])
                formatted.append(f"Results: {results_str}")

            return "\n  ".join(formatted) if formatted else "No event elements extracted"

        return str(event_elements)

    def _get_previous_indices(self, current_idx):
        return list(range(0, current_idx))

    def _format_history_with_entities(self, indices):
        if not indices:
            return "No previous historical events are available."

        lines = []

        for rank, idx in enumerate(indices, start=1):
            item = self.dataset[idx]
            date = self._format_date(item.get("Date", None))

            update_entities = item.get("Update_Entities", [])
            event_elements = item.get("Event_Elements", {})

            entities_text = self._format_entities(update_entities)
            elements_text = self._format_event_elements(event_elements)

            lines.append(f"{rank}. Date: {date}")
            lines.append(f"   Entities: {entities_text}")
            lines.append(f"   Event Elements: {elements_text}")
            lines.append("")

        return "\n".join(lines)

    def _select_random_history(self, current_idx):
        previous_indices = self._get_previous_indices(current_idx)

        if len(previous_indices) == 0:
            selected = []
        elif len(previous_indices) <= self.history_k:
            selected = previous_indices
        else:
            rng = random.Random(self.random_seed + current_idx)
            selected = rng.sample(previous_indices, self.history_k)

        selected = sorted(selected)
        return self._format_history_with_entities(selected)

    def _select_recent_history(self, current_idx):
        previous_indices = self._get_previous_indices(current_idx)

        if not previous_indices:
            selected = []
        else:
            selected = previous_indices[-self.history_k:]

        return self._format_history_with_entities(selected)

    def _select_retrieved_history(self, current_idx):
        item = self.dataset[current_idx]

        historical_associations = item.get("historical_associations", [])

        if not historical_associations:
            logger.warning(f"Sample {current_idx}: historical_associations is empty or missing")
            return "No retrieved historical events available (historical_associations field is empty)."

        top_associations = historical_associations[:self.history_k]

        indices = []
        for assoc in top_associations:
            if isinstance(assoc, dict) and "index" in assoc:
                indices.append(assoc["index"])
            else:
                logger.warning(f"Sample {current_idx}: association format abnormal: {assoc}")

        if not indices:
            return "No valid retrieved historical events found."

        return self._format_history_with_entities(indices)

    def _construct_update_entity_element_prompt(self, item):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        prompt = f"""
### Entity-Focused Event Summary Generation

Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Instructions:
1. Generate a concise summary focusing on the key entities and event elements provided.
2. Identify the main actors, locations, and concepts from the entities.
3. Use the event elements to understand the core components of the event (subjects, actions, objects, results).
4. Keep the summary factual and entity-focused.
5. Do not add external information.
6. Output only the final summary in English. Do not output your reasoning steps or formatting markers.

Generate the final summary:
"""
        return prompt.strip()

    def _construct_update_entity_element_cot_prompt(self, item):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        prompt = f"""
### Entity-Focused Event Summary Generation with Chain of Thought

Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Let's think step by step to generate a concise summary:

Step 1 - Identify main actors and entities: Look at the entities to find who or what is involved in this event.

Step 2 - Analyze event components: Use the event elements to understand the subjects, actions, objects, and results.

Step 3 - Synthesize information: Combine the entities and event elements to form a coherent understanding of what happened.

Step 4 - Generate final summary: Based on the analysis above, produce a concise factual summary.

Instructions:
1. Follow the thinking steps above to analyze the event.
2. Based on your analysis, generate a concise summary focusing on the key entities and event elements.
3. Keep the summary factual and entity-focused.
4. Do not add external information.
5. Output only the final summary in English. Do not output your reasoning steps.

Final Summary:
"""
        return prompt.strip()

    def _construct_random_history_entity_prompt(self, item, current_idx):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        random_history_text = self._select_random_history(current_idx)

        prompt = f"""
### Entity-Focused Event Summary Generation with Random Historical Events

Current Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Random Historical Events (with their Entities and Event Elements):
{random_history_text}

Instructions:
1. Generate a concise summary focusing on the current event's key entities and event elements.
2. Use the random historical events only if they are directly relevant to the current event.
3. Compare entities and event elements between current and historical events when relevant.
4. If the historical events do not clearly support a connection, do not force such a connection.
5. Keep the summary factual and entity-focused.
6. Do not add external information.
7. Output only the final summary in English. Do not output formatting markers.

Generate the final summary:
"""
        return prompt.strip()

    def _construct_recent_history_entity_prompt(self, item, current_idx):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        recent_history_text = self._select_recent_history(current_idx)

        prompt = f"""
### Entity-Focused Event Summary Generation with Recent Historical Events

Current Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Recent Historical Events (with their Entities and Event Elements):
{recent_history_text}

Instructions:
1. Generate a concise summary focusing on the current event's key entities and event elements.
2. Use the recent historical events only if they help explain the current event.
3. Compare entities and event elements between current and recent events to identify patterns or connections.
4. Explain the background, development, or context of the current event when supported by the provided information.
5. Do not assume that recent events are causally related unless the connection is supported.
6. Keep the summary factual and entity-focused.
7. Do not add external information.
8. Output only the final summary in English. Do not output formatting markers.

Generate the final summary:
"""
        return prompt.strip()

    def _construct_retrieved_history_entity_prompt(self, item, current_idx):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        retrieved_history_text = self._select_retrieved_history(current_idx)

        prompt = f"""
### Entity-Focused Event Summary Generation with Retrieved Historical Events

Current Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Retrieved Historical Events (most semantically similar, with their Entities and Event Elements):
{retrieved_history_text}

Instructions:
1. Generate a concise summary focusing on the current event's key entities and event elements.
2. Use the retrieved historical events to provide context and background for the current event.
3. These events were selected based on semantic similarity to the current update.
4. Compare entities and event elements between current and retrieved events when relevant.
5. Keep the summary factual and entity-focused.
6. Do not add external information.
7. Output only the final summary in English. Do not output formatting markers.

Generate the final summary:
"""
        return prompt.strip()

    def _construct_retrieved_history_entity_cot_prompt(self, item, current_idx):
        date = self._format_date(item.get("Date", None))
        update_entities = item.get("Update_Entities", [])
        event_elements = item.get("Event_Elements", {})

        entities_text = self._format_entities(update_entities)
        elements_text = self._format_event_elements(event_elements)

        retrieved_history_text = self._select_retrieved_history(current_idx)

        prompt = f"""
### Entity-Focused Event Summary Generation with Retrieved Historical Events and Chain of Thought

Current Event Information:
Date: {date}

Key Entities from Current Update:
{entities_text}

Important Event Elements:
{elements_text}

Retrieved Historical Events (most semantically similar, with their Entities and Event Elements):
{retrieved_history_text}

Let's think step by step to generate a concise summary:

Step 1 - Understand the current event: Analyze the entities and event elements of the current update.

Step 2 - Analyze retrieved historical events: Examine the historical events that are semantically similar to the current event.

Step 3 - Identify connections: Compare entities, actions, subjects, and objects between current and retrieved events.

Step 4 - Generate summary: Based on the analysis above, produce a concise factual summary that incorporates relevant historical context.

Instructions:
1. Follow the thinking steps above to analyze the event and its relation to retrieved historical events.
2. Use the retrieved historical events to provide context and background when relevant.
3. Based on your analysis, generate a concise summary focusing on the key entities and event elements.
4. Keep the summary factual and entity-focused.
5. Do not add external information.
6. Output only the final summary in English. Do not output your reasoning steps.

Final Summary:
"""
        return prompt.strip()

    def _construct_prompt(self, item, current_idx):
        if self.baseline_type == "update_entity_element":
            return self._construct_update_entity_element_prompt(item)

        elif self.baseline_type == "update_entity_element_cot":
            return self._construct_update_entity_element_cot_prompt(item)

        elif self.baseline_type == "random_history_entity":
            return self._construct_random_history_entity_prompt(item, current_idx)

        elif self.baseline_type == "recent_history_entity":
            return self._construct_recent_history_entity_prompt(item, current_idx)

        elif self.baseline_type == "retrieved_history_entity":
            return self._construct_retrieved_history_entity_prompt(item, current_idx)

        elif self.baseline_type == "retrieved_history_entity_cot":
            return self._construct_retrieved_history_entity_cot_prompt(item, current_idx)

        else:
            raise ValueError(
                f"Unknown baseline_type: {self.baseline_type}. "
                f"Available: update_entity_element, update_entity_element_cot, random_history_entity, "
                f"recent_history_entity, retrieved_history_entity, retrieved_history_entity_cot, "
                f"structured_full_background"
            )

    def _call_api(self, prompt):
        url = f"{self.api_base}/chat/completions"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            result = response.json()["choices"][0]["message"]["content"].strip()

            print(f"\n[{self.baseline_type}] Generated result:\n{result}\n")

            return result

        except requests.exceptions.HTTPError as e:
            error_msg = f"HTTP error {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            print(f"API call result: Generation failed - API error - {error_msg[:80]}")
            return f"Generation failed: API error - {error_msg[:80]}"

        except Exception as e:
            logger.error(f"API call exception: {str(e)}")
            print(f"API call result: Generation failed - unknown error - {str(e)[:80]}")
            return f"Generation failed: unknown error - {str(e)[:80]}"

    def generate_summaries(self):
        total = len(self.dataset)
        summaries = []

        for i in tqdm(range(total), desc=f"Generating baseline: {self.baseline_type}"):
            item = self.dataset[i]

            try:
                prompt = self._construct_prompt(item, i)
                summary = self._call_api(prompt)
                summaries.append(summary)

            except Exception as e:
                logger.error(f"Sample {i} processing exception: {str(e)}")
                summaries.append(f"Generation failed: processing exception - {str(e)[:80]}")
                print(f"Sample {i} processing failed: {str(e)}")

        return summaries

    def save_results(self, output_path):
        summaries = self.generate_summaries()
        dataset = self.dataset

        success_count = sum(
            1 for r in summaries
            if r and "Generation failed" not in str(r)
        )

        logger.info(f"Batch processing complete, success: {success_count}/{len(dataset)}")

        if "new_summary" in dataset.features:
            dataset = dataset.remove_column("new_summary")

        dataset = dataset.add_column("new_summary", summaries)
        dataset.save_to_disk(output_path)

        logger.info(f"Saved to {output_path}")

        print("\n=== Processing Summary ===")
        print(f"Baseline type: {self.baseline_type}")
        print(f"Total samples: {len(dataset)}")
        print(f"Successfully generated: {success_count}")
        print(f"Failed: {len(dataset) - success_count}")
        print(f"Saved field: new_summary")
        print(f"Output path: {output_path}")


if __name__ == "__main__":
    generator = BaselineSummaryGenerator(
        dataset_path="path/to/your/dataset",
        api_key="your-api-key-here",
        baseline_type="update_entity_element"
    )
    generator.save_results("path/to/output")
