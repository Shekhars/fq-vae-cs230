# FSQ Train and Eval

## Setup
```bash
pip install -r requirements.tx
```

## Data Format
The script expects pre-computed embeddings in NumPy format:
1.  **Document Embeddings:** A **directory** containing chunked files named `embeddings-*.npy` (e.g., `embeddings-000.npy`, `embeddings-001.npy`).
2.  **Query Embeddings:** A **single file** (e.g., `queries.npy`).

*Note: All arrays must be shape `[N, Dimension]`. The script assumes an input dimension of 512, though it warns rather than fails if different.*

## Usage

```bash
python fsq_consolidated.py \
  --doc_dir /path/to/doc_embeddings_folder \
  --query_path /path/to/queries.npy \
  --out_dir ./experiments/fsq_output \
  --gpu_ids 0,1,2,3 \
  --B_values 256,512 \
  --fsq_code_types binary,ternary
```

### Key Arguments
| Argument | Description | Default |
| :--- | :--- | :--- |
| `--doc_dir` | Directory containing `embeddings-*.npy` files. | **Required** |
| `--query_path` | Path to the single `.npy` query file. | **Required** |
| `--out_dir` | Directory to save models, codes, and results. | **Required** |
| `--gpu_ids` | Comma-separated list of GPU IDs to use (e.g., `0,1`). | `0,1,2,3` |
| `--fsq_code_types`| Quantization types to run: `binary`, `ternary`, or both. | `binary,ternary` |
| `--B_values` | Target code dimensions (latent size) to test. | `256,512` |
| `--max_docs` | Max number of docs to load from disk. | `16,000,000` |
| `--max_train_docs`| Number of docs used to train the Autoencoder. | `2,000,000` |
| `--epochs_ae` | Training epochs for the Autoencoder. | `10` |
| `--eval_K` | Comma-separated list of K values for Recall@K. | `100,500` |
| `--oversample_factors` | Reranking depth multipliers (M). Candidates retrieved = `K * M`. | `10.0,20.0,30.0` |

## Output
The script generates the following in `out_dir`:

1.  **`results_summary.csv`**: The main results file containing Recall@K metrics for every configuration.
2.  **`fsq_models/`**: Saved PyTorch state dictionaries for the trained Autoencoders.
3.  **`fsq_codes/`**: Quantized document and query codes (numpy arrays).
4.  **`gt_cache/`**: Cached Ground Truth indices (indices/distances) to speed up future runs.
5.  **`missed_ranks/`**: CSVs detailing specific ground truth documents that were missed during retrieval (for debugging).

## How it Works
1.  **Ground Truth:** Computes exact nearest neighbors for queries using FAISS on the original float32 embeddings.
2.  **Training:** Trains a simple MLP Autoencoder with FSQ quantization (Binary or Ternary) in the bottleneck.
3.  **Encoding:** Passes all documents and queries through the trained model to get discrete codes.
4.  **Retrieval:**
    *   If `top_k <= 2048`, uses **FAISS GPU** for fast KNN search.
    *   If `top_k > 2048`, uses a **PyTorch Multi-GPU** implementation that is substantially slower than FAISS.
5.  **Scoring:**
    *   **Binary:** Standard dot product.
    *   **Ternary:** "Match-only" scoring (only non-zero signs matching counts towards score).