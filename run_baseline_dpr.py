"""
DPR Baseline Runner using HippoRAG's built-in DPR methods.
Uses HippoRAG.index() for indexing (which builds the graph but we ignore it at retrieval),
and HippoRAG.rag_qa_dpr() for pure dense-passage retrieval + QA.
"""
import os
import json
import logging

from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.utils.config_utils import BaseConfig
from src.hipporag.utils.misc_utils import string_to_bool

# ---------------------------------------------------------------------------
# User-configurable parameters
# ---------------------------------------------------------------------------
DATASET = "musique"
SAVE_DIR = f"outputs/{DATASET}_baseline_dpr"

# Qwen API configuration
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_NAME = "qwen-max"          # change to qwen-plus / qwen-turbo if needed
EMBEDDING_NAME = "nvidia/NV-Embed-v2"

# If you don't have 20GB VRAM, fallback to:
# EMBEDDING_NAME = "facebook/contriever-msmarco"

# Set to True for the first run; False to reuse existing embeddings/graph
FORCE_INDEX_FROM_SCRATCH = False
# Set to False to reuse the pre-computed OpenIE results shipped with the repo
FORCE_OPENIE_FROM_SCRATCH = False

# ---------------------------------------------------------------------------
# Helper functions (copied from main.py for self-containment)
# ---------------------------------------------------------------------------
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


def get_gold_answers(samples):
    gold_answers = []
    for sample in samples:
        gold_ans = None
        if 'answer' in sample or 'gold_ans' in sample:
            gold_ans = sample.get('answer') or sample.get('gold_ans')
        elif 'reference' in sample:
            gold_ans = sample['reference']
        elif 'obj' in sample:
            gold_ans = list(set(
                [sample['obj']] + sample.get('possible_answers', [])
                + [sample.get('o_wiki_title', '')] + sample.get('o_aliases', [])
            ))
        assert gold_ans is not None
        if isinstance(gold_ans, str):
            gold_ans = [gold_ans]
        assert isinstance(gold_ans, list)
        gold_ans = set(gold_ans)
        if 'answer_aliases' in sample:
            gold_ans.update(sample['answer_aliases'])
        gold_answers.append(gold_ans)
    return gold_answers


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    corpus_path = f"reproduce/dataset/{DATASET}_corpus.json"
    with open(corpus_path, "r") as f:
        corpus = json.load(f)
    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]

    samples = json.load(open(f"reproduce/dataset/{DATASET}.json", "r"))
    all_queries = [s['question'] for s in samples]
    gold_answers = get_gold_answers(samples)
    try:
        gold_docs = get_gold_docs(samples, DATASET)
        assert len(all_queries) == len(gold_docs) == len(gold_answers)
    except Exception:
        gold_docs = None

    config = BaseConfig(
        save_dir=SAVE_DIR,
        llm_base_url=LLM_BASE_URL,
        llm_name=LLM_NAME,
        dataset=DATASET,
        embedding_model_name=EMBEDDING_NAME,
        force_index_from_scratch=FORCE_INDEX_FROM_SCRATCH,
        force_openie_from_scratch=FORCE_OPENIE_FROM_SCRATCH,
        rerank_dspy_file_path="src/hipporag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json",
        retrieval_top_k=200,
        linking_top_k=5,
        max_qa_steps=3,
        qa_top_k=5,
        graph_type="facts_and_sim_passage_node_unidirectional",
        embedding_batch_size=8,
        max_new_tokens=None,
        corpus_len=len(corpus),
        openie_mode="online",
    )

    hipporag = HippoRAG(global_config=config)
    hipporag.index(docs)

    # Use HippoRAG's built-in DPR pipeline (StandardRAG is broken)
    queries_solutions, all_response_message, all_metadata, overall_retrieval_result, overall_qa_results = \
        hipporag.rag_qa_dpr(queries=all_queries, gold_docs=gold_docs, gold_answers=gold_answers)

    print("\n" + "=" * 60)
    print("DPR BASELINE RESULTS")
    print("=" * 60)
    print("Retrieval:", overall_retrieval_result)
    print("QA:", overall_qa_results)
    print("=" * 60)

    # Save results to file for later comparison
    output_path = os.path.join(SAVE_DIR, "baseline_dpr_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "retrieval": overall_retrieval_result,
            "qa": overall_qa_results,
        }, f, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
