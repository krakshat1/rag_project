"""
EVALUATION — measures RAG quality using RAGAS framework.

Metrics measured:
  - faithfulness:        does the answer stick to the retrieved context?
  - answer_relevancy:    does the answer actually address the question?
  - context_recall:      did we retrieve the right chunks?
  - context_precision:   are the retrieved chunks relevant?

Usage:
  python evaluate.py                   # runs eval on built-in test set
  python evaluate.py --log-wandb       # also logs results to Weights & Biases

The test set is 20 questions Akshat wrote from his drug discovery domain knowledge.
These cover the core topics in his PubMed corpus.
"""

import argparse
import json
import time
from datetime import datetime

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import config
from rag_chain import ask, get_llm
from retriever import load_vector_db, retrieve


# ── Test questions (write from your own knowledge — these are examples) ─────
# Replace/expand these with real questions from your domain!
TEST_QUESTIONS = [
    {
        "question": "What is the graph convolutional network propagation rule?",
        "ground_truth": "The GCN propagation rule is H(l+1) = sigma(D̃^(-1/2) Ã D̃^(-1/2) H(l) W(l)), where Ã is the adjacency matrix with added self-loops and D̃ is the corresponding degree matrix.",
    },
    {
        "question": "How is molecular graph representation used in drug discovery?",
        "ground_truth": "Molecules are represented as graphs where atoms are nodes and bonds are edges. Graph neural networks can learn molecular fingerprints from these graphs for property prediction tasks like binding affinity.",
    },
    {
        "question": "What are the advantages of GNN over traditional molecular fingerprints for drug discovery?",
        "ground_truth": "GNNs learn task-specific features from molecular graphs and preserve structural context, while traditional fingerprints like ECFP hash substructures into fixed bits, losing positional and contextual information.",
    },
    {
        "question": "What is protein-ligand docking and how is it scored?",
        "ground_truth": "Protein-ligand docking is a computational method to predict the preferred binding orientation of a small molecule in a protein binding site. Scoring functions estimate binding affinity based on van der Waals forces, hydrogen bonds, and electrostatic interactions.",
    },
    {
        "question": "What datasets are commonly used for training molecular property prediction models?",
        "ground_truth": "Common benchmark datasets include MoleculeNet (BBBP, BACE, HIV, ESOL), ChEMBL, PubChem BioAssay, and DUD-E for virtual screening.",
    },
    {
        "question": "How does message passing neural network differ from spectral GCN?",
        "ground_truth": "MPNNs aggregate neighbor information in the spatial domain by passing messages along edges, while spectral GCNs apply graph convolutions in the frequency domain using the graph Laplacian. MPNNs are more flexible for molecular graphs of varying sizes.",
    },
    {
        "question": "What is the role of attention mechanism in graph neural networks for molecular tasks?",
        "ground_truth": "Attention mechanisms in Graph Attention Networks (GAT) assign learnable weights to neighbor contributions, allowing the model to focus on more relevant atoms and bonds when predicting molecular properties.",
    },
    {
        "question": "What is transfer learning in the context of molecular property prediction?",
        "ground_truth": "Transfer learning involves pre-training a GNN on large unlabeled molecular datasets and fine-tuning on small labeled datasets. This addresses the data scarcity problem common in drug discovery.",
    },
    {
        "question": "How is ROC-AUC used to evaluate drug binding classification models?",
        "ground_truth": "ROC-AUC measures the model's ability to distinguish binders from non-binders across all classification thresholds. An AUC of 0.5 is random, while 1.0 is perfect. It is preferred over accuracy for imbalanced datasets common in drug discovery.",
    },
    {
        "question": "What is virtual screening in drug discovery?",
        "ground_truth": "Virtual screening is a computational approach to search libraries of small molecules for those most likely to bind to a drug target. It can be structure-based (using 3D protein structure) or ligand-based (using known active compounds).",
    },
]


def run_evaluation(log_wandb: bool = False) -> dict:
    """Runs RAGAS evaluation and returns scores."""
    db = load_vector_db()
    llm = get_llm()

    print(f"\nRunning evaluation on {len(TEST_QUESTIONS)} questions...")
    start_time = time.time()

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i, item in enumerate(TEST_QUESTIONS, 1):
        print(f"  [{i}/{len(TEST_QUESTIONS)}] {item['question'][:60]}...")
        result = ask(item["question"], db, top_k=config.TOP_K, llm=llm)
        questions.append(item["question"])
        answers.append(result["answer"])
        contexts.append([c["content"] for c in result["sources"][:config.TOP_K]])
        ground_truths.append(item["ground_truth"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    print("\nRunning RAGAS metrics...")
    if config.USE_LOCAL_LLM:
        from langchain_ollama import ChatOllama
        from langchain_huggingface import HuggingFaceEmbeddings
        eval_llm = ChatOllama(model=config.LOCAL_MODEL_NAME, temperature=0.0)
        eval_embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    else:
        eval_llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=config.OPENAI_API_KEY)
        eval_embeddings = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY)

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )

    total_time = time.time() - start_time
    results = {
        "timestamp": datetime.now().isoformat(),
        "num_questions": len(TEST_QUESTIONS),
        "top_k": config.TOP_K,
        "embedding_model": config.EMBEDDING_MODEL,
        "llm_model": config.OPENAI_MODEL,
        "faithfulness": round(float(scores["faithfulness"]), 4),
        "answer_relevancy": round(float(scores["answer_relevancy"]), 4),
        "context_recall": round(float(scores["context_recall"]), 4),
        "context_precision": round(float(scores["context_precision"]), 4),
        "eval_time_seconds": round(total_time, 1),
    }

    # Save results
    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    _print_results(results)

    if log_wandb:
        _log_to_wandb(results)

    return results


def _print_results(results: dict):
    print("\n" + "="*55)
    print("RAGAS EVALUATION RESULTS")
    print("="*55)
    print(f"  Faithfulness:        {results['faithfulness']:.4f}")
    print(f"  Answer Relevancy:    {results['answer_relevancy']:.4f}")
    print(f"  Context Recall:      {results['context_recall']:.4f}")
    print(f"  Context Precision:   {results['context_precision']:.4f}")
    print("="*55)
    print(f"  Questions: {results['num_questions']}  |  top_k: {results['top_k']}")
    print(f"  LLM: {results['llm_model']}  |  Embed: {results['embedding_model'].split('/')[-1]}")
    print(f"  Time: {results['eval_time_seconds']}s")
    print("="*55)
    print("\nResults saved to eval_results.json")
    print("\nFill these into the results table in projects/project-01-rag-drug-discovery.md!")


def _log_to_wandb(results: dict):
    """Logs evaluation results to Weights & Biases."""
    try:
        import wandb
        wandb.init(project=config.WANDB_PROJECT, config={
            "top_k": results["top_k"],
            "embedding_model": results["embedding_model"],
            "llm_model": results["llm_model"],
        })
        wandb.log({
            "faithfulness": results["faithfulness"],
            "answer_relevancy": results["answer_relevancy"],
            "context_recall": results["context_recall"],
            "context_precision": results["context_precision"],
        })
        wandb.finish()
        print("Results logged to Weights & Biases.")
    except Exception as e:
        print(f"W&B logging failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG system using RAGAS")
    parser.add_argument("--log-wandb", action="store_true", help="Log results to W&B")
    args = parser.parse_args()
    run_evaluation(log_wandb=args.log_wandb)
