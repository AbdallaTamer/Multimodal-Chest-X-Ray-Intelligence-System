# Multimodal Chest X-Ray Intelligence System

A production-grade, dual-mode AI architecture for automated **Report Generation** and **Retrieval-Augmented Generation (RAG) Question Answering** on the MIMIC-CXR dataset.

Designed specifically to run natively under a strict **4GB VRAM constraint** via a Cold-Swap Singleton Memory Manager and 4-bit NF4 quantization.

---

## Project Structure

```
.
├── api/                    # FastAPI backend — REST endpoints for inference
│   └── main.py
├── data_processing/        # Dataset download and QA synthesis scripts
│   ├── setup_and_download.py
│   └── generate_qa.py
├── frontend/               # Streamlit UI — Memory Pulse + RAG comparison dashboard
│   └── app.py
├── models/                 # Core ML pipeline modules
│   ├── colpali_rag.py      # ColPali Late Interaction (MaxSim) retrieval pipeline
│   ├── clip_baseline.py    # CLIP Cosine Similarity baseline retrieval pipeline
│   ├── medgemma_gen.py     # MedGemma-1.5-4b-it report generation module
│   └── evaluate.py         # Offline BLEU/ROUGE/Top-K evaluation loop
├── utils/
│   └── memory_manager.py   # Cold-Swap Singleton — core VRAM orchestration engine
├── data/                   # (gitignored) Dataset and generated indices live here
├── requirements.txt
└── README.md
```

---

## System Requirements

- **Python:** 3.10 – 3.12 (tested on 3.12)
- **GPU:** NVIDIA GPU with **4GB+ VRAM** (CUDA required)
- **RAM:** 16GB+ System RAM recommended (index embeddings are CPU-offloaded)
- **OS:** Windows 10/11 or Linux

---

## Step 1: Environment Setup

1. **Create and Activate a Virtual Environment:**
   ```bash
   python -m venv venv
   # Activate (Windows):
   venv\Scripts\activate
   # Activate (Linux/macOS):
   source venv/bin/activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Step 2: Data Acquisition & Preprocessing

The system uses the Kaggle API to fetch the MIMIC-CXR dataset.

1. **Download the MIMIC-CXR `p10` subset:**
   ```bash
   python data_processing/setup_and_download.py
   ```
   *(Configures Kaggle credentials and downloads the dataset into `data/`.)*

2. **Generate the Synthesized QA Dataset:**
   The MIMIC-CXR dataset lacks explicit Q&A pairs. This script uses Radiology Assistant heuristics to extract structured QA from the raw text reports.
   ```bash
   python data_processing/generate_qa.py
   ```
   *(Outputs `data/qa_dataset.json`.)*

---

## Step 3: Indexing the RAG Databases

Before using the QA modes, build the local vector indices for both retrieval pipelines.

```bash
python models/colpali_rag.py
python models/clip_baseline.py
```

This creates `data/colpali_index.pt` and `data/clip_index.pt` by processing images one-by-one and offloading embeddings to System RAM to stay within the VRAM budget.

> **Note:** The default `limit=5` in each script processes 5 images for a quick test. Increase it to index more of the dataset.

---

## Step 4: Running the Application

The system uses two separate processes to isolate GPU usage.

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Streamlit UI:**
```bash
streamlit run frontend/app.py
```

The UI will open automatically at `http://localhost:8501`.

---

## Step 5: Engineering for Constrained Environments

This architecture was designed to run within a strict **4GB VRAM** constraint without OOM errors. We implemented a **Cold-Swap Singleton** that dynamically loads and unloads models between GPU and System RAM on demand, and we patched the initialization sequences to preserve `bitsandbytes` 4-bit quantization state against `transformers` v5.8 architectural changes.

### Hardware-Aware Decision Matrix

| Component | Device | Precision | Reason |
|-----------|--------|-----------|--------|
| **Retrieval (MaxSim/Cosine)** | CPU (RAM) | FP32 | Prevent VRAM spikes during high-k matrix searches. |
| **Generation (MedGemma)** | GPU (VRAM) | 4-Bit (NF4) | Fit 4B parameters in 4GB local memory using `bitsandbytes`. |
| **Orchestration** | Singleton | N/A | Strict gating to prevent simultaneous model loading. |

---

## Model Overview

| Model | Role | Source |
|-------|------|--------|
| `google/medgemma-1.5-4b-it` | Grounded report generation | Hugging Face |
| `vidore/colpali` | Late Interaction (MaxSim) retrieval | Hugging Face |
| `openai/clip-vit-base-patch32` | Cosine Similarity baseline retrieval | Hugging Face |

All models are downloaded automatically on first run via `transformers` and cached locally.
