"""Load existing HippoRAG index and re-run retrieval evaluation only."""
import json
import logging
from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.utils.config_utils import BaseConfig

DATASET = "musique"
SAVE_DIR = f"outputs/{DATASET}"

LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_NAME = "qwen-max"
EMBEDDING_NAME = "nvidia/NV-Embed-v2"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

config = BaseConfig(
    save_dir=SAVE_DIR,
    llm_base_url=LLM_BASE_URL,
    llm_name=LLM_NAME,
    dataset=DATASET,
    embedding_model_name=EMBEDDING_NAME,
    force_index_from_scratch=False,
    force_openie_from_scratch=False,
    retrieval_top_k=200,
    linking_top_k=5,
    qa_top_k=5,
    corpus_len=11656,
    openie_mode="online",
)

hipporag = HippoRAG(global_config=config)

# Load queries and gold docs
samples = json.load(open(f"reproduce/dataset/{DATASET}.json", "r"))
queries = [s['question'] for s in samples]

def get_gold_docs(samples, dataset_name=None):
    gold_docs = []
    for sample in samples:
        if 'supporting_facts' in sample:
            gold_title = set([item[0] for item in sample['supporting_facts']])
            gold_title_and_content_list = [item for item in sample['context'] if item[0] in gold_title]
            if dataset_name and dataset_name.startswith('hotpotqa'):
                gold_doc = [item[0] + '\n' + ''.join(item[1]) for item in gold_title_and_content_list]
            else:
                gold_doc = [item[0] + '\n' + ' '.join(item[1]) for item in gold_title_and_content_list]
        elif 'contexts' in sample:
            gold_doc = [item['title'] + '\n' + item['text'] for item in sample['contexts'] if item['is_supporting']]
        else:
            assert 'paragraphs' in sample
            gold_paragraphs = [item for item in sample['paragraphs']
                               if ('is_supporting' not in item) or item['is_supporting']]
            gold_doc = [item['title'] + '\n' + (item.get('text') or item.get('paragraph_text', ''))
                        for item in gold_paragraphs]
        gold_doc = list(set(gold_doc))
        gold_docs.append(gold_doc)
    return gold_docs

gold_docs = get_gold_docs(samples, DATASET)

results, metrics = hipporag.retrieve(queries=queries, gold_docs=gold_docs)

print("\n" + "=" * 60)
print("HIPPORAG RETRIEVAL RESULTS")
print("=" * 60)
print(metrics)
print("=" * 60)
