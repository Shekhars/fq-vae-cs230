"""
FSQ Autoencoder Training and Evaluation.
Requiements: 
    torch, numpy, faiss, (for train and KNN)
    ruff (optional but the tool I use for linting and formatting)
"""

import argparse
import csv
import glob
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import faiss

# -------------------------------- Constants & Helpers --------------------------------
FAISS_GPU_MAX_K = 2048


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


# -------------------------------- Data Loading --------------------------------
def load_doc_embeddings(doc_dir: Path, max_docs: int) -> np.ndarray:
    paths = sorted(glob.glob(str(doc_dir / "embeddings-*.npy")))
    if not paths:
        raise FileNotFoundError(f"No embeddings-*.npy found in {doc_dir}")

    emb_list = []
    total = 0
    for p in paths:
        arr = np.load(p, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"File {p} has shape {arr.shape}, expected 2D")
        n = arr.shape[0]
        remaining = max_docs - total if max_docs > 0 else n
        if remaining <= 0:
            break
        if remaining < n:
            logging.info("Loading partial chunk %s: %d rows (of %d)", p, remaining, n)
            chunk = np.array(arr[:remaining], dtype=np.float32)
            emb_list.append(chunk)
            total += remaining
            break
        else:
            logging.info("Loading full chunk %s: %d rows", p, n)
            chunk = np.array(arr, dtype=np.float32)
            emb_list.append(chunk)
            total += n

    docs = np.vstack(emb_list)
    logging.info("Loaded %d document embeddings from %s", docs.shape[0], doc_dir)
    return docs


def load_query_embeddings(query_path: Path, max_queries: int) -> np.ndarray:
    arr = np.load(query_path, mmap_mode="r")
    if arr.ndim != 2:
        raise ValueError(f"Query file {query_path} has shape {arr.shape}, expected 2D")
    if max_queries > 0 and max_queries < arr.shape[0]:
        logging.info(
            "Loading %d / %d queries from %s", max_queries, arr.shape[0], query_path
        )
        arr = arr[:max_queries]
    else:
        logging.info("Loaded %d queries from %s", arr.shape[0], query_path)
    return np.array(arr, dtype=np.float32)


class NumpyArrayDataset(Dataset):
    """Simple Dataset wrapper around a 2D NumPy array (float32)."""

    def __init__(self, array: np.ndarray):
        assert array.ndim == 2
        self.array = array

    def __len__(self) -> int:
        return self.array.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.array[idx])


# -------------------------------- FSQ Model and Training --------------------------------
class BinaryFSQ(nn.Module):
    """
    Finite Scalar Quantization for binary codes {-1, +1} per dimension.
    Uses tanh for bounding, then sign, then straight-through estimator (STE).
    """

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Bound to roughly (-1,1)
        y = torch.tanh(x / self.scale)
        # Discrete {-1,+1}
        z_hat = y.sign()
        # STE: forward=z_hat, grad wrt y
        return (z_hat - y).detach() + y


class TernaryFSQ(nn.Module):
    """
    Finite Scalar Quantization for ternary codes {-1, 0, +1}.
    Uses tanh for bounding, then a fixed threshold for 0 region, then STE.
    """

    def __init__(self, threshold: float = 0.3, scale: float = 1.0):
        super().__init__()
        self.threshold = threshold
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(x / self.scale)
        with torch.no_grad():
            z_hat = torch.zeros_like(y)
            z_hat[y > self.threshold] = 1.0
            z_hat[y < -self.threshold] = -1.0
        # STE
        return (z_hat - y).detach() + y


class FSQAutoEncoder(nn.Module):
    """
    Simple MLP encoder + FSQ quantizer + MLP decoder.
    Input:  [batch, 512]
    Output: (z_hat [batch, B], x_recon [batch, 512]) if return_recon=True
            z_hat [batch, B] otherwise
    """

    def __init__(
        self,
        d_in: int = 512,
        d_hidden: int = 1024,
        d_latent: int = 256,
        code_type: str = "binary",
        fsq_scale: float = 1.0,
        ternary_threshold: float = 0.3,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_latent = d_latent
        self.code_type = code_type

        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_latent),
        )

        if code_type == "binary":
            self.quantizer = BinaryFSQ(scale=fsq_scale)
        elif code_type == "ternary":
            self.quantizer = TernaryFSQ(threshold=ternary_threshold, scale=fsq_scale)
        else:
            raise ValueError(f"Unknown code_type: {code_type}")

        self.decoder = nn.Sequential(
            nn.Linear(d_latent, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_in),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        y = self.encoder(x)
        z_hat = self.quantizer(y)
        return z_hat

    def decode(self, z_hat: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_hat)

    def forward(self, x: torch.Tensor, return_recon: bool = True):
        z_hat = self.encode(x)
        if return_recon:
            x_rec = self.decode(z_hat)
            return z_hat, x_rec
        else:
            return z_hat


def fsq_recon_loss(
    x: torch.Tensor,
    x_rec: torch.Tensor,
    y_latent: torch.Tensor,
    alpha_cos: float,
    beta_reg: float,
) -> torch.Tensor:
    """
    Reconstruction + cosine + latent L2 regularization.
    """
    mse = F.mse_loss(x_rec, x)
    cos = 1.0 - F.cosine_similarity(x_rec, x, dim=-1).mean()
    reg = (y_latent.pow(2).sum(dim=-1).mean()) if beta_reg > 0.0 else 0.0
    return mse + alpha_cos * cos + beta_reg * reg


def train_fsq_model_with_docs_all(
    model: FSQAutoEncoder,
    docs_train: np.ndarray,
    docs_all: np.ndarray,
    device: torch.device,
    epochs_ae: int,
    batch_size_docs: int,
    lr: float,
    weight_decay: float,
    alpha_cos: float,
    beta_reg: float,
    log_interval: int = 100,
) -> None:
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        logging.info("Using DataParallel on %d GPUs", torch.cuda.device_count())
        model = nn.DataParallel(model)

    # Ensure float32
    docs_train = docs_train.astype(np.float32, copy=False)
    docs_all = docs_all.astype(np.float32, copy=False)

    docs_dataset = NumpyArrayDataset(docs_train)
    docs_loader = DataLoader(
        docs_dataset,
        batch_size=batch_size_docs,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )

    model_to_opt = model.module if isinstance(model, nn.DataParallel) else model
    optimizer = torch.optim.AdamW(
        model_to_opt.parameters(), lr=lr, weight_decay=weight_decay
    )

    step = 0
    for epoch in range(1, epochs_ae + 1):
        model.train()
        running_loss = 0.0
        for i, batch_docs in enumerate(docs_loader, start=1):
            batch_docs = batch_docs.to(device, non_blocking=True)
            z_hat, x_rec = model(batch_docs, return_recon=True)
            # latent (for reg)
            with torch.no_grad():
                if isinstance(model, nn.DataParallel):
                    y_latent = model.module.encoder(batch_docs)
                else:
                    y_latent = model.encoder(batch_docs)

            loss = fsq_recon_loss(batch_docs, x_rec, y_latent, alpha_cos, beta_reg)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            step += 1

            if i % log_interval == 0:
                avg = running_loss / log_interval
                logging.info(
                    "[AE] Epoch %d, step %d, batch %d, recon_loss=%.6f",
                    epoch,
                    step,
                    i,
                    avg,
                )
                running_loss = 0.0


def encode_all_embeddings(
    model: FSQAutoEncoder,
    data: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    """
    Encode all embeddings with FSQ model into discrete codes.
    data: [N, 512] float32
    returns: [N, B] float32 in {-1,+1} or {-1,0,+1}
    """
    model = model.to(device)
    model.eval()

    # Use DataParallel if available
    if torch.cuda.device_count() > 1:
        logging.info("Encoding with DataParallel on %d GPUs", torch.cuda.device_count())
        model = nn.DataParallel(model)

    data = data.astype(np.float32, copy=False)
    N, dim = data.shape
    assert (
        dim == model.module.d_in if isinstance(model, nn.DataParallel) else model.d_in
    )

    codes = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            x = torch.from_numpy(data[start:end]).to(device, non_blocking=True)
            z_hat = model(x, return_recon=False)
            codes.append(z_hat.cpu().numpy().astype(np.float32))
            if (start // batch_size) % 100 == 0:
                logging.info("Encoded %d / %d rows", end, N)

    return np.vstack(codes)


# -------------------------------- Search / Evaluation Utils --------------------------------
def compute_recall_at_k(
    I_gt: np.ndarray,
    I_cand: np.ndarray,
    eval_K: List[int],
    oversample: float = None,
) -> Dict[int, float]:
    n_q, K_gt = I_gt.shape
    _, C = I_cand.shape
    max_K = max(eval_K)
    if max_K > K_gt:
        raise ValueError(f"max eval K={max_K} > K_gt={K_gt}")

    recalls: Dict[int, float] = {}

    for K in eval_K:
        if oversample is None:
            topC_k = C
        else:
            topC_k = min(int(math.ceil(K * oversample)), C)

        hits = 0
        total = n_q * K

        for i in range(n_q):
            cand_set = set(I_cand[i, :topC_k])
            gt_top = I_gt[i, :K]
            hits += sum((idx in cand_set) for idx in gt_top)

        recalls[K] = hits / total if total > 0 else 0.0

    return recalls


def log_missed_ranks(
    exp_id: str,
    I_gt: np.ndarray,
    I_cand: np.ndarray,
    eval_K: List[int],
    out_dir: Path,
    oversample: float = None,
) -> None:
    n_q, K_gt = I_gt.shape
    _, C = I_cand.shape

    missed_dir = out_dir / "missed_ranks"
    ensure_dir(missed_dir)
    out_path = missed_dir / f"{exp_id}_missed_ranks.csv"

    logging.info("Writing missed rank log for %s to %s", exp_id, out_path)

    with out_path.open("w") as f:
        f.write("exp_id,query_id,K,rank,doc_id\n")
        for qi in range(n_q):
            for K in eval_K:
                if oversample is None:
                    topC_k = C
                else:
                    topC_k = min(int(math.ceil(K * oversample)), C)
                cand_set = set(I_cand[qi, :topC_k])

                for r_idx in range(K):
                    doc_id = int(I_gt[qi, r_idx])
                    if doc_id not in cand_set:
                        rank = r_idx + 1
                        f.write(f"{exp_id},{qi},{K},{rank},{doc_id}\n")


def quantize_perdim_binary(x: np.ndarray) -> np.ndarray:
    codes = np.empty_like(x, dtype=np.float32)
    np.greater_equal(x, 0.0, out=codes)
    codes *= 2.0
    codes -= 1.0
    return codes


def quantize_perdim_ternary(x: np.ndarray, T: float) -> np.ndarray:
    codes = np.zeros_like(x, dtype=np.float32)
    pos_mask = x > T
    neg_mask = x < -T
    codes[pos_mask] = 1.0
    codes[neg_mask] = -1.0
    return codes


def faiss_multi_gpu_search(
    data: np.ndarray,  # [Nc, D]
    queries: np.ndarray,  # [Q, D]
    metric: str,
    K: int,
    gpu_ids: List[int],
    base_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multi-GPU search over 'data' using GpuIndexFlat on each GPU.
    """
    assert K <= FAISS_GPU_MAX_K, f"K={K} exceeds FAISS GPU limit {FAISS_GPU_MAX_K}"

    Nc, dim = data.shape
    Q, d_q = queries.shape
    if d_q != dim:
        raise ValueError(f"data dim {dim} != query dim {d_q}")

    n_dev = len(gpu_ids)
    if n_dev == 0:
        raise ValueError("gpu_ids must be non-empty")

    # Split data across GPUs
    boundaries = np.linspace(0, Nc, n_dev + 1, dtype=int)
    data_sub = []
    offsets_sub = []
    for i in range(n_dev):
        s = boundaries[i]
        e = boundaries[i + 1]
        if s >= e:
            data_sub.append(None)
            offsets_sub.append(0)
        else:
            data_sub.append(np.ascontiguousarray(data[s:e], dtype=np.float32))
            offsets_sub.append(s)

    # Build per-GPU indices
    gpu_indices = []
    for dev_idx, gid in enumerate(gpu_ids):
        sub = data_sub[dev_idx]
        if sub is None:
            gpu_indices.append(None)
            continue
        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = int(gid)
        cfg.useFloat16 = True 

        if metric == "ip":
            idx = faiss.GpuIndexFlatIP(res, dim, cfg)
        elif metric == "l2":
            idx = faiss.GpuIndexFlatL2(res, dim, cfg)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        idx._gpu_res = res
        idx.add(sub)
        gpu_indices.append(idx)

    queries_c = np.ascontiguousarray(queries, dtype=np.float32)
    per_dev_D = []
    per_dev_I = []

    for dev_idx, idx in enumerate(gpu_indices):
        if idx is None:
            continue
        D_dev, I_dev = idx.search(queries_c, K)
        I_dev = I_dev + base_idx + offsets_sub[dev_idx]
        per_dev_D.append(D_dev)
        per_dev_I.append(I_dev)

    if not per_dev_D:
        raise RuntimeError("No data on any GPU in faiss_multi_gpu_search")

    D_all = np.empty((Q, K), dtype=np.float32)
    I_all = np.empty((Q, K), dtype=np.int64)

    for qi in range(Q):
        D_list = [D[qi] for D in per_dev_D]
        I_list = [I[qi] for I in per_dev_I]
        catD = np.concatenate(D_list)
        catI = np.concatenate(I_list)

        if metric == "ip":
            idx_top = np.argpartition(catD, -K)[-K:]
            idx_top = idx_top[np.argsort(-catD[idx_top])]
        else:  # l2
            idx_top = np.argpartition(catD, K)[:K]
            idx_top = idx_top[np.argsort(catD[idx_top])]

        D_all[qi] = catD[idx_top]
        I_all[qi] = catI[idx_top]

    return D_all, I_all


def compute_ground_truth(
    docs: np.ndarray,
    queries: np.ndarray,
    K_gt: int,
    gpu_ids: List[int],
    cache_dir: Path,
    chunk_size_docs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multi-GPU ground truth using FAISS GpuIndexFlat (manual sharding).
    """
    metric = "ip"
    ensure_dir(cache_dir)
    n_docs, dim = docs.shape
    n_queries = queries.shape[0]

    if K_gt > FAISS_GPU_MAX_K:
        raise ValueError(f"K_gt={K_gt} > FAISS GPU limit {FAISS_GPU_MAX_K}; ")

    gt_prefix = cache_dir / f"gt_docs{n_docs}_q{n_queries}_K{K_gt}_{metric}"
    idx_path = gt_prefix.with_suffix(".indices.npy")
    dist_path = gt_prefix.with_suffix(".distances.npy")

    if idx_path.exists() and dist_path.exists():
        logging.info("Loading cached ground truth from %s", gt_prefix)
        D_gt = np.load(dist_path)
        I_gt = np.load(idx_path)
        return D_gt, I_gt

    logging.info(
        "Computing ground truth (metric=%s, K=%d) for %d queries over %d docs",
        metric,
        K_gt,
        n_queries,
        n_docs,
    )

    worse_val = -np.inf
    D_gt = np.full((n_queries, K_gt), worse_val, dtype=np.float32)
    I_gt = np.full((n_queries, K_gt), -1, dtype=np.int64)
    queries_c = np.ascontiguousarray(queries, dtype=np.float32)

    for start in range(0, n_docs, chunk_size_docs):
        end = min(start + chunk_size_docs, n_docs)
        logging.info("GT: processing doc chunk [%d:%d)", start, end)
        docs_chunk = np.ascontiguousarray(docs[start:end], dtype=np.float32)

        D_chunk, I_chunk = faiss_multi_gpu_search(
            data=docs_chunk,
            queries=queries_c,
            metric=metric,
            K=K_gt,
            gpu_ids=gpu_ids,
            base_idx=start,
        )

        for qi in range(n_queries):
            prevD = D_gt[qi]
            prevI = I_gt[qi]
            newD = D_chunk[qi]
            newI = I_chunk[qi]

            catD = np.concatenate([prevD, newD])
            catI = np.concatenate([prevI, newI])

            idx_top = np.argpartition(catD, -K_gt)[-K_gt:]
            idx_top = idx_top[np.argsort(-catD[idx_top])]

            D_gt[qi] = catD[idx_top]
            I_gt[qi] = catI[idx_top]

    logging.info("Saving ground truth to %s", gt_prefix)
    np.save(dist_path, D_gt)
    np.save(idx_path, I_gt)

    return D_gt, I_gt


def run_experiment_faiss(
    code_type: str,
    code_dim: int,
    T: float,
    oversample: float,
    docs: np.ndarray,
    queries: np.ndarray,
    doc_proj: np.ndarray,
    query_proj: np.ndarray,
    I_gt: np.ndarray,
    eval_K: List[int],
    gpu_ids: List[int],
    out_dir: Path,
    exp_id: str,
    T_label: str,
    topC: int,
    chunk_size_docs: int,
) -> None:
    """FAISS multi-GPU path for quantized search when topC <= 2048."""
    metric = "ip"
    n_docs, dim = docs.shape
    n_queries = queries.shape[0]

    logging.info(
        "[FAISS path] code_type=%s, code_dim=%d, topC=%d <= %d, GPUs=%s",
        code_type,
        code_dim,
        topC,
        FAISS_GPU_MAX_K,
        gpu_ids,
    )

    if code_type == "perdim_binary":
        query_codes = quantize_perdim_binary(queries)
    elif code_type == "perdim_ternary":
        query_codes = quantize_perdim_ternary(queries, T)
    else:
        raise ValueError(f"Unknown code_type: {code_type}")

    query_codes = np.ascontiguousarray(query_codes, dtype=np.float32)
    worse_val = -np.inf
    D_cand = np.full((n_queries, topC), worse_val, dtype=np.float32)
    I_cand = np.full((n_queries, topC), -1, dtype=np.int64)

    logging.info(
        "Building doc codes chunk-wise and searching (FAISS, topC=%d)...", topC
    )
    for start in range(0, n_docs, chunk_size_docs):
        end = min(start + chunk_size_docs, n_docs)
        logging.info("  [FAISS] Doc chunk [%d:%d)", start, end)

        if code_type == "perdim_binary":
            x_chunk = docs[start:end]
            codes_chunk = quantize_perdim_binary(x_chunk)
        elif code_type == "perdim_ternary":
            x_chunk = docs[start:end]
            codes_chunk = quantize_perdim_ternary(x_chunk, T)
        else:
            raise ValueError(f"Unknown code_type: {code_type}")

        codes_chunk = np.ascontiguousarray(codes_chunk, dtype=np.float32)

        D_chunk, I_chunk = faiss_multi_gpu_search(
            data=codes_chunk,
            queries=query_codes,
            metric=metric,
            K=topC,
            gpu_ids=gpu_ids,
            base_idx=start,
        )

        for qi in range(n_queries):
            prevD = D_cand[qi]
            prevI = I_cand[qi]
            newD = D_chunk[qi]
            newI = I_chunk[qi]

            catD = np.concatenate([prevD, newD])
            catI = np.concatenate([prevI, newI])

            idx_top = np.argpartition(catD, -topC)[-topC:]
            idx_top = idx_top[np.argsort(-catD[idx_top])]

            D_cand[qi] = catD[idx_top]
            I_cand[qi] = catI[idx_top]

    recalls = compute_recall_at_k(I_gt, I_cand, eval_K, oversample=oversample)
    logging.info(
        "Recalls for %s [FAISS]: %s",
        exp_id,
        {k: round(v, 4) for k, v in recalls.items()},
    )
    log_missed_ranks(
        exp_id=exp_id,
        I_gt=I_gt,
        I_cand=I_cand,
        eval_K=eval_K,
        out_dir=out_dir,
        oversample=oversample,
    )

    results_path = out_dir / "results_summary_v2.csv"
    header_needed = not results_path.exists()
    with results_path.open("a") as f:
        if header_needed:
            cols = [
                "exp_id",
                "code_type",
                "code_dim",
                "threshold",
                "oversample",
                "n_docs",
                "n_queries",
            ] + [f"recall_at_{k}" for k in eval_K]
            f.write(",".join(cols) + "\n")

        row = [
            exp_id,
            code_type,
            str(code_dim),
            T_label,
            f"{oversample:.3f}",
            str(n_docs),
            str(n_queries),
        ] + [f"{recalls[k]:.6f}" for k in eval_K]
        f.write(",".join(row) + "\n")


def run_experiment_torch(
    code_type: str,
    code_dim: int,
    T: float,
    oversample: float,
    docs: np.ndarray,
    queries: np.ndarray,
    doc_proj: np.ndarray,
    query_proj: np.ndarray,
    I_gt: np.ndarray,
    eval_K: List[int],
    gpu_ids: List[int],
    out_dir: Path,
    exp_id: str,
    T_label: str,
    topC: int,
    chunk_size_docs: int,
    batch_size_queries: int,
) -> None:
    """Multi-GPU PyTorch path for quantized search when topC > 2048."""
    metric = "ip"
    n_docs, dim = docs.shape
    n_queries = queries.shape[0]

    logging.info(
        "[TORCH multi-GPU path] code_type=%s, code_dim=%d, topC=%d > %d, GPUs=%s",
        code_type,
        code_dim,
        topC,
        FAISS_GPU_MAX_K,
        gpu_ids,
    )

    if code_type == "perdim_binary":
        query_codes = quantize_perdim_binary(queries)
    elif code_type == "perdim_ternary":
        query_codes = quantize_perdim_ternary(queries, T)
    else:
        raise ValueError(f"Unknown code_type: {code_type}")

    query_codes = np.ascontiguousarray(query_codes, dtype=np.float32)

    devices = [torch.device(f"cuda:{gid}") for gid in gpu_ids]
    n_dev = len(devices)

    worse_val = -np.inf

    # Global candidate buffers
    D_cand_dot = np.full((n_queries, topC), worse_val, dtype=np.float32)
    I_cand_dot = np.full((n_queries, topC), -1, dtype=np.int64)
    D_cand_new = np.full((n_queries, topC), worse_val, dtype=np.float32)
    I_cand_new = np.full((n_queries, topC), -1, dtype=np.int64)

    for start in range(0, n_docs, chunk_size_docs):
        end = min(start + chunk_size_docs, n_docs)
        logging.info("  [torch] Doc chunk [%d:%d)", start, end)

        if code_type == "perdim_binary":
            x_chunk = docs[start:end]
            codes_chunk = quantize_perdim_binary(x_chunk)
        elif code_type == "perdim_ternary":
            x_chunk = docs[start:end]
            codes_chunk = quantize_perdim_ternary(x_chunk, T)
        else:
            raise ValueError(f"Unknown code_type: {code_type}")

        codes_chunk = np.ascontiguousarray(codes_chunk, dtype=np.float32)
        Nc = codes_chunk.shape[0]

        # Split this chunk across devices
        boundaries = np.linspace(0, Nc, n_dev + 1, dtype=int)
        codes_per_dev = []
        global_offsets = []
        for di in range(n_dev):
            s_local = boundaries[di]
            e_local = boundaries[di + 1]
            if s_local >= e_local:
                codes_per_dev.append(None)
                global_offsets.append(0)
            else:
                codes_per_dev.append(codes_chunk[s_local:e_local])
                global_offsets.append(s_local)

        # Pre-move doc subchunks and their squared versions to each GPU
        codes_gpu = []
        codes_sq_gpu = []
        for di, dev in enumerate(devices):
            if codes_per_dev[di] is None:
                codes_gpu.append(None)
                codes_sq_gpu.append(None)
            else:
                t = torch.from_numpy(codes_per_dev[di]).to(dev)
                codes_gpu.append(t)
                codes_sq_gpu.append(t * t)

        # Loop over query batches
        for q_start in range(0, n_queries, batch_size_queries):
            q_end = min(q_start + batch_size_queries, n_queries)
            q_batch = query_codes[q_start:q_end]

            per_dev_scores_dot = []
            per_dev_indices_dot = []
            per_dev_scores_new = []
            per_dev_indices_new = []

            for di, dev in enumerate(devices):
                codes_dev = codes_gpu[di]
                codes_sq_dev = codes_sq_gpu[di]
                if codes_dev is None:
                    continue

                q_batch_gpu = torch.from_numpy(q_batch).to(dev)
                Nc_dev = codes_dev.shape[0]
                k_local = min(topC, Nc_dev)

                # plain dot product on {-1,0,1}
                scores_dot = torch.matmul(q_batch_gpu, codes_dev.T)
                top_scores_dot, top_idx_dot = torch.topk(
                    scores_dot, k_local, dim=1, largest=True, sorted=False
                )

                # TODO: Trying this new scoring method: count matching non-zero signs only - eval later
                q_sq = q_batch_gpu * q_batch_gpu
                scores_nonzero = torch.matmul(q_sq, codes_sq_dev.T)
                scores_new = 0.5 * (scores_dot + scores_nonzero)
                top_scores_new, top_idx_new = torch.topk(
                    scores_new, k_local, dim=1, largest=True, sorted=False
                )

                per_dev_scores_dot.append(top_scores_dot.detach().cpu().numpy())
                per_dev_indices_dot.append(
                    top_idx_dot.detach().cpu().numpy() + start + global_offsets[di]
                )
                per_dev_scores_new.append(top_scores_new.detach().cpu().numpy())
                per_dev_indices_new.append(
                    top_idx_new.detach().cpu().numpy() + start + global_offsets[di]
                )

                del q_batch_gpu, scores_dot, q_sq, scores_nonzero, scores_new
                del top_scores_dot, top_idx_dot, top_scores_new, top_idx_new
                torch.cuda.empty_cache()

            # Merge device results
            for bi in range(q_end - q_start):
                qi = q_start + bi

                # Merge DOT
                prevD = D_cand_dot[qi]
                prevI = I_cand_dot[qi]
                newD = (
                    np.concatenate(
                        [
                            per_dev_scores_dot[j][bi]
                            for j in range(len(per_dev_scores_dot))
                        ]
                    )
                    if per_dev_scores_dot
                    else np.array([])
                )
                newI = (
                    np.concatenate(
                        [
                            per_dev_indices_dot[j][bi]
                            for j in range(len(per_dev_indices_dot))
                        ]
                    )
                    if per_dev_indices_dot
                    else np.array([])
                )

                if len(newD) > 0:
                    catD = np.concatenate([prevD, newD])
                    catI = np.concatenate([prevI, newI])
                    idx_top = np.argpartition(catD, -topC)[-topC:]
                    idx_top = idx_top[np.argsort(-catD[idx_top])]
                    D_cand_dot[qi] = catD[idx_top]
                    I_cand_dot[qi] = catI[idx_top]

                # Merge NEW
                prevD = D_cand_new[qi]
                prevI = I_cand_new[qi]
                newD = (
                    np.concatenate(
                        [
                            per_dev_scores_new[j][bi]
                            for j in range(len(per_dev_scores_new))
                        ]
                    )
                    if per_dev_scores_new
                    else np.array([])
                )
                newI = (
                    np.concatenate(
                        [
                            per_dev_indices_new[j][bi]
                            for j in range(len(per_dev_indices_new))
                        ]
                    )
                    if per_dev_indices_new
                    else np.array([])
                )

                if len(newD) > 0:
                    catD = np.concatenate([prevD, newD])
                    catI = np.concatenate([prevI, newI])
                    idx_top = np.argpartition(catD, -topC)[-topC:]
                    idx_top = idx_top[np.argsort(-catD[idx_top])]
                    D_cand_new[qi] = catD[idx_top]
                    I_cand_new[qi] = catI[idx_top]

        for t in codes_gpu:
            if t is not None:
                del t
        for t in codes_sq_gpu:
            if t is not None:
                del t
        torch.cuda.empty_cache()

    recalls_old = compute_recall_at_k(I_gt, I_cand_dot, eval_K, oversample=oversample)
    recalls_new = compute_recall_at_k(I_gt, I_cand_new, eval_K, oversample=oversample)

    logging.info(
        "Recalls for %s [torch multi-GPU, OLD scoring]: %s",
        exp_id,
        {k: round(v, 4) for k, v in recalls_old.items()},
    )
    logging.info(
        "Recalls for %s [torch multi-GPU, NEW scoring]: %s",
        exp_id,
        {k: round(v, 4) for k, v in recalls_new.items()},
    )

    log_missed_ranks(
        exp_id=exp_id,
        I_gt=I_gt,
        I_cand=I_cand_new,
        eval_K=eval_K,
        out_dir=out_dir,
        oversample=oversample,
    )

    results_path = out_dir / "results_summary_v2.csv"
    header_needed = not results_path.exists()
    with results_path.open("a") as f:
        if header_needed:
            cols = [
                "exp_id",
                "code_type",
                "code_dim",
                "threshold",
                "oversample",
                "n_docs",
                "n_queries",
            ] + [f"recall_at_{k}" for k in eval_K]
            f.write(",".join(cols) + "\n")

        row = [
            exp_id,
            code_type,
            str(code_dim),
            T_label,
            f"{oversample:.3f}",
            str(n_docs),
            str(n_queries),
        ] + [f"{recalls_new[k]:.6f}" for k in eval_K]
        f.write(",".join(row) + "\n")


# -------------------------------- FSQ Evaluation --------------------------------
def run_fsq_eval_for_config(
    docs_codes: np.ndarray,
    queries_codes: np.ndarray,
    I_gt: np.ndarray,
    eval_K: List[int],
    gpu_ids: List[int],
    out_dir: Path,
    completed: Dict[str, bool],
    fsq_type: str,  # "binary" or "ternary"
    B: int,
    oversample_factors: List[float],
    chunk_size_docs: int,
    batch_size_queries_eval: int,
) -> None:
    """
    For a given FSQ config (fsq_type, training_mode, B), run the full oversampled
    recall evaluation.
    """
    n_docs, _ = docs_codes.shape
    n_queries = queries_codes.shape[0]
    max_K = max(eval_K)

    code_type_for_eval = "perdim_binary" if fsq_type == "binary" else "perdim_ternary"
    T_for_eval = None if fsq_type == "binary" else 0.5
    T_label = "none" if T_for_eval is None else f"{T_for_eval:.6f}"

    for oversample in oversample_factors:
        topC = min(int(math.ceil(max_K * oversample)), n_docs)
        if topC < max_K:
            raise ValueError(f"topC={topC} < max_K={max_K} (oversample={oversample})")

        exp_id = (
            f"fsq_{fsq_type}_autoencoder_B{B}_M{oversample}_"
            f"docs{n_docs}_q{n_queries}"
        )

        if completed.get(exp_id, False):
            logging.info("Skipping already-completed FSQ eval %s", exp_id)
            continue

        logging.info(
            "=== FSQ eval %s ===\n"
            " fsq_type=%s, autoencoder_B=%d, oversample=%.2f, topC=%d",
            exp_id,
            fsq_type,
            B,
            oversample,
            topC,
        )

        if topC <= FAISS_GPU_MAX_K:
            run_experiment_faiss(
                code_type=code_type_for_eval,
                code_dim=B,
                T=T_for_eval,
                oversample=oversample,
                docs=docs_codes,
                queries=queries_codes,
                doc_proj=None,
                query_proj=None,
                I_gt=I_gt,
                eval_K=eval_K,
                gpu_ids=gpu_ids,
                out_dir=out_dir,
                exp_id=exp_id,
                T_label=T_label,
                topC=topC,
                chunk_size_docs=chunk_size_docs,
            )
        else:
            run_experiment_torch(
                code_type=code_type_for_eval,
                code_dim=B,
                T=T_for_eval,
                oversample=oversample,
                docs=docs_codes,
                queries=queries_codes,
                doc_proj=None,
                query_proj=None,
                I_gt=I_gt,
                eval_K=eval_K,
                gpu_ids=gpu_ids,
                out_dir=out_dir,
                exp_id=exp_id,
                T_label=T_label,
                topC=topC,
                chunk_size_docs=chunk_size_docs,
                batch_size_queries=batch_size_queries_eval,
            )

        completed[exp_id] = True
        completed_path = out_dir / "completed_experiments.json"
        with completed_path.open("w") as f:
            json.dump(completed, f, indent=2, sort_keys=True)

        logging.info("FSQ experiment %s complete.", exp_id)


def summarize_results(out_dir: Path, eval_K: List[int]) -> None:
    results_path = out_dir / "results_summary_v2.csv"
    if not results_path.exists():
        logging.warning("No results_summary_v2.csv found in %s", out_dir)
        return

    rows = []
    with results_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        logging.warning("results_summary_v2.csv is empty.")
        return

    max_k = max(eval_K)
    recall_col = f"recall_at_{max_k}"

    fsq_rows = [r for r in rows if r["exp_id"].startswith("fsq_")]
    baseline_rows = [r for r in rows if not r["exp_id"].startswith("fsq_")]

    def safe_float(x, default=0.0):
        try:
            return float(x)
        except Exception:
            return default

    fsq_rows.sort(key=lambda r: safe_float(r.get(recall_col, 0.0)), reverse=True)
    baseline_rows.sort(key=lambda r: safe_float(r.get(recall_col, 0.0)), reverse=True)

    logging.info("==== Top FSQ experiments (sorted by %s) ====", recall_col)
    for r in fsq_rows[:20]:
        logging.info(
            "exp_id=%s, code_type=%s, code_dim=%s, oversample=%s, %s=%.6f",
            r["exp_id"],
            r["code_type"],
            r["code_dim"],
            r["oversample"],
            recall_col,
            safe_float(r.get(recall_col, 0.0)),
        )


# -------------------------------- Main --------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="FSQ binary/ternary training + eval on top of quantized recall harness."
    )
    # Data paths
    parser.add_argument("--doc_dir", type=str, required=True)
    parser.add_argument("--query_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    # Data sizes
    parser.add_argument("--max_docs", type=int, default=16_000_000)
    parser.add_argument("--max_train_docs", type=int, default=2_000_000)
    parser.add_argument("--max_eval_queries", type=int, default=20_000)
    parser.add_argument(
        "--max_train_queries", type=int, default=200_000
    )
    # Ground Truth Top-K
    parser.add_argument("--K_gt", type=int, default=500)
    # FSQ configs
    parser.add_argument("--fsq_code_types", type=str, default="binary,ternary")
    parser.add_argument("--B_values", type=str, default="256,512")
    # Training hyperparams
    parser.add_argument("--epochs_ae", type=int, default=10)
    parser.add_argument("--batch_size_docs", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--alpha_cos", type=float, default=0.1)
    parser.add_argument("--beta_reg", type=float, default=1e-4)
    # Eval hyperparams
    parser.add_argument("--eval_K", type=str, default="100,500")
    parser.add_argument("--oversample_factors", type=str, default="10.0,20.0,30.0")
    parser.add_argument("--gpu_ids", type=str, default="0,1,2,3")
    parser.add_argument("--chunk_size_docs_eval", type=int, default=1_000_000)
    parser.add_argument("--batch_size_queries_eval", type=int, default=1024)
    # Caching control
    parser.add_argument("--rerun_training", action="store_true")
    parser.add_argument("--rerun_encoding", action="store_true")
    parser.add_argument("--rerun_eval", action="store_true")
    # Logging
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Parse FSQ lists
    fsq_code_types = [t.strip() for t in args.fsq_code_types.split(",") if t.strip()]
    B_values = parse_int_list(args.B_values)
    eval_K = parse_int_list(args.eval_K)
    oversample_factors = parse_float_list(args.oversample_factors)
    gpu_ids = parse_int_list(args.gpu_ids)

    if not gpu_ids:
        raise ValueError("At least one GPU ID must be provided via --gpu_ids")

    # Directories
    doc_dir = Path(args.doc_dir)
    query_path = Path(args.query_path)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    fsq_model_dir = out_dir / "fsq_models"
    fsq_code_dir = out_dir / "fsq_codes"
    ensure_dir(fsq_model_dir)
    ensure_dir(fsq_code_dir)

    # Device
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no GPU detected.")
    device = torch.device(f"cuda:{gpu_ids[0]}")

    # Load data
    logging.info("Loading doc embeddings from %s (max_docs=%d)", doc_dir, args.max_docs)
    docs_all = load_doc_embeddings(doc_dir, max_docs=args.max_docs)
    n_docs, dim = docs_all.shape
    logging.info("Loaded %d docs with dim=%d", n_docs, dim)

    max_queries_to_load = max(args.max_eval_queries, args.max_train_queries)
    logging.info(
        "Loading query embeddings from %s (max_queries=%d)",
        query_path,
        max_queries_to_load,
    )
    queries_all = load_query_embeddings(query_path, max_queries=max_queries_to_load)
    n_queries_all, dim_q = queries_all.shape
    logging.info("Loaded %d queries with dim=%d", n_queries_all, dim_q)

    if dim != 512:
        logging.warning(
            "Doc embedding dimension is %d (not 512). Proceeding anyway.", dim
        )
    if dim_q != dim:
        raise ValueError(f"doc dim {dim} != query dim {dim_q}")

    # Training subsets
    n_train_docs = min(args.max_train_docs, n_docs)
    n_eval_queries = min(args.max_eval_queries, n_queries_all)
    n_train_queries = min(args.max_train_queries, n_eval_queries)

    docs_train = docs_all[:n_train_docs]
    queries_eval = queries_all[:n_eval_queries]

    logging.info(
        "Training on %d docs, %d queries; evaluating on %d queries",
        n_train_docs,
        n_train_queries,
        n_eval_queries,
    )

    # Compute ground truth using original embeddings
    gt_cache_dir = out_dir / "gt_cache"
    ensure_dir(gt_cache_dir)

    D_gt, I_gt = compute_ground_truth(
        docs=docs_all,
        queries=queries_eval,
        K_gt=args.K_gt,
        gpu_ids=gpu_ids,
        cache_dir=gt_cache_dir,
        chunk_size_docs=args.chunk_size_docs_eval,
    )

    # Cache completed experiments
    completed_path = out_dir / "completed_experiments.json"
    if completed_path.exists() and not args.rerun_eval:
        with completed_path.open("r") as f:
            completed = json.load(f)
        logging.info("Loaded %d completed experiments", len(completed))
    else:
        if completed_path.exists() and args.rerun_eval:
            logging.info(
                "rerun_eval is set; ignoring existing completed_experiments.json"
            )
        completed = {}

    # FSQ training + encoding + eval
    for fsq_type in fsq_code_types:
        if fsq_type not in ("binary", "ternary"):
            raise ValueError(f"Unknown fsq_type: {fsq_type}")
        for B in B_values:
            exp_tag = f"fsq_{fsq_type}_autoencoder_B{B}"
            model_path = fsq_model_dir / f"{exp_tag}.pt"
            docs_codes_path = fsq_code_dir / f"{exp_tag}_docs.npy"
            queries_codes_path = fsq_code_dir / f"{exp_tag}_queries.npy"

            # Train model
            if model_path.exists() and not args.rerun_training:
                logging.info("Skipping training for %s (checkpoint exists).", exp_tag)
            else:
                logging.info("Training FSQ model %s", exp_tag)
                model = FSQAutoEncoder(
                    d_in=dim,
                    d_hidden=1024,
                    d_latent=B,
                    code_type=fsq_type,
                    fsq_scale=1.0,
                    ternary_threshold=0.3,
                )
                train_fsq_model_with_docs_all(
                    model=model,
                    docs_train=docs_train,
                    docs_all=docs_all,
                    device=device,
                    epochs_ae=args.epochs_ae,
                    batch_size_docs=args.batch_size_docs,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    alpha_cos=args.alpha_cos,
                    beta_reg=args.beta_reg,
                    log_interval=50,
                )
                # Save model weights
                model_to_save = model
                if isinstance(model_to_save, nn.DataParallel):
                    model_to_save = model_to_save.module
                torch.save(model_to_save.state_dict(), model_path)
                logging.info("Saved FSQ model weights to %s", model_path)

            # Encode docs & queries
            if (
                docs_codes_path.exists()
                and queries_codes_path.exists()
                and not args.rerun_encoding
            ):
                logging.info("Skipping encoding for %s (codes exist).", exp_tag)
                docs_codes = np.load(docs_codes_path, mmap_mode="r")
                queries_codes_all = np.load(queries_codes_path, mmap_mode="r")
            else:
                logging.info("Encoding all docs/queries for %s", exp_tag)
                model = FSQAutoEncoder(
                    d_in=dim,
                    d_hidden=1024,
                    d_latent=B,
                    code_type=fsq_type,
                    fsq_scale=1.0,
                    ternary_threshold=0.3,
                )
                state_dict = torch.load(model_path, map_location="cpu")
                model.load_state_dict(state_dict)

                docs_codes = encode_all_embeddings(
                    model=model,
                    data=docs_all,
                    device=device,
                    batch_size=8192,
                )

                queries_codes_all = encode_all_embeddings(
                    model=model,
                    data=queries_all,
                    device=device,
                    batch_size=4096,
                )

                # Save codes to disk 
                np.save(docs_codes_path, docs_codes)
                np.save(queries_codes_path, queries_codes_all)

            queries_codes_eval = np.array(
                queries_codes_all[:n_eval_queries], dtype=np.float32
            )
            docs_codes = np.array(docs_codes, dtype=np.float32)

            run_fsq_eval_for_config(
                docs_codes=docs_codes,
                queries_codes=queries_codes_eval,
                I_gt=I_gt,
                eval_K=eval_K,
                gpu_ids=gpu_ids,
                out_dir=out_dir,
                completed=completed,
                fsq_type=fsq_type,
                B=B,
                oversample_factors=oversample_factors,
                chunk_size_docs=args.chunk_size_docs_eval,
                batch_size_queries_eval=args.batch_size_queries_eval,
            )

    summarize_results(out_dir, eval_K)
    logging.info("All FSQ training + eval experiments completed.")


if __name__ == "__main__":
    main()
