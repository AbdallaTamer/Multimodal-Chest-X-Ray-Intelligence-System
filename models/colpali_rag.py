import os
import json
import torch
import logging
import numpy as np
import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from PIL import Image
from typing import List, Dict, Tuple
from utils.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

class ColPaliRAG:
    """
    Handles the Retrieval-Augmented Generation pipeline using ColPali for indexing/retrieval 
    and MedGemma for grounded answer generation. Implements strict CPU offloading for embeddings
    and respects the 4GB VRAM limit.
    """
    def __init__(self, data_dir: str = "data/mimic-cxr-dataset/official_data_iccv_final/files/p10"):
        self.data_dir = Path(data_dir)
        self.memory_manager = MemoryManager()
        
        # Save indices in the data directory
        self.index_path = Path(__file__).parent.parent / "data" / "colpali_index.pt"
        self.metadata_path = Path(__file__).parent.parent / "data" / "colpali_metadata.json"
        
        # In-memory storage for CPU offloading
        self.embeddings_cpu = []
        self.metadata = []

    def _load_index(self) -> bool:
        """Loads the pre-computed index and metadata from disk to system RAM."""
        if self.index_path.exists() and self.metadata_path.exists():
            logger.info("Loading existing ColPali index from disk into System RAM...")
            self.embeddings_cpu = torch.load(self.index_path)
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
            return True
        return False

    def build_index(self, limit: int = 5):
        """
        Processes images in a batch size of 1 to conserve VRAM.
        Extracts multi-vector embeddings and offloads them to System RAM (CPU).
        Saves the final index to disk.
        """
        if self._load_index():
            logger.info("Index already exists. Skipping build. Delete index files to rebuild.")
            return

        if not self.data_dir.exists():
            logger.error(f"Data directory not found: {self.data_dir}. Ensure download script ran successfully.")
            return

        logger.info("Building ColPali index... (Batch Size: 1)")
        # Load ColPali (automatically unloads MedGemma/CLIP if they were in VRAM)
        model, processor = self.memory_manager.load_colpali()
        
        count = 0
        # Iterate through p10 directory structure
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.jpg'):
                    if limit and count >= limit:
                        break
                        
                    image_path = Path(root) / file
                    
                    # MIMIC-CXR pairs the .txt report with the study.
                    # As a heuristic for indexing, we look for a .txt file in the same directory.
                    report_path = image_path.with_suffix('.txt')
                    
                    try:
                        image = Image.open(image_path).convert("RGB")
                        
                        # Use process_images() — the ColPali-specific method for image-only
                        # processing. The generic processor() call triggers strict image-token
                        # count validation in transformers 5.8.0 and crashes on every image.
                        inputs = processor.process_images([image])
                        inputs = {k: v.to(model.device) for k, v in inputs.items()}
                        
                        with torch.no_grad():
                            embeddings = model(**inputs)
                        
                        # CRITICAL MEMORY HACK: Move embedding to CPU immediately to save VRAM
                        emb_cpu = embeddings.cpu().squeeze(0) # [Num_Patches, Dim]
                        self.embeddings_cpu.append(emb_cpu)
                        
                        self.metadata.append({
                            "image_path": str(image_path),
                            "report_path": str(report_path) if report_path.exists() else None
                        })
                        
                        count += 1
                        logger.info(f"Indexed image {count}/{limit if limit else 'All'}")
                        
                    except Exception as e:
                        logger.error(f"Error indexing {image_path}: {e}")
                        
            if limit and count >= limit:
                break
                
        # Save embeddings and metadata to disk
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.embeddings_cpu, self.index_path)
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f)
            
        logger.info(f"Successfully indexed {len(self.metadata)} images. Index saved to disk.")

    def _score_late_interaction(self, query_emb: torch.Tensor, doc_embs: List[torch.Tensor]) -> List[float]:
        """
        Computes MaxSim between the query embeddings and each document's patch embeddings.
        All operations are done on System RAM (CPU) to respect VRAM limits.
        """
        scores = []
        query_emb = query_emb.to(torch.float32) # [N_q, D]
        
        for doc in doc_embs:
            doc = doc.to(torch.float32) # [N_d, D]
            # Similarity matrix: [N_q, N_d]
            sim_matrix = torch.matmul(query_emb, doc.T)
            # MaxSim: max over document tokens for each query token, then sum over query tokens
            score = sim_matrix.max(dim=1).values.sum().item()
            scores.append(score)
            
        return scores

    def retrieve(self, query: str, top_k: int = 1) -> List[Dict]:
        """
        Embeds query using ColPali, calculates MaxSim, and returns top K documents and their reports.
        """
        if not self.embeddings_cpu:
            if not self._load_index():
                raise ValueError("Index not found. Please run build_index() first.")
                
        model, processor = self.memory_manager.load_colpali()
        
        logger.info(f"Retrieving context for query: '{query}'")
        # ColPali uses a specific query prefix or process
        inputs = processor.process_queries([query]).to(model.device)
        
        with torch.no_grad():
            query_emb = model(**inputs).cpu().squeeze(0)
            
        # Perform Late Interaction Similarity Search on CPU
        scores = self._score_late_interaction(query_emb, self.embeddings_cpu)
        
        # Get top K indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append(self.metadata[idx])
            
        return results

    def ask_question(self, query: str, top_k: int = 1) -> dict:
        """
        Full RAG pipeline: 
        1. Retrieve context using ColPali.
        2. Unload ColPali, load MedGemma.
        3. Generate answer using MedGemma.
        """
        # Step 1: Retrieval
        retrieved_docs = self.retrieve(query, top_k=top_k)
        
        context_text = ""
        for i, doc in enumerate(retrieved_docs):
            if doc['report_path'] and Path(doc['report_path']).exists():
                with open(doc['report_path'], 'r') as f:
                    report_content = f.read()
                context_text += f"--- Report {i+1} ---\n{report_content}\n\n"
            else:
                context_text += f"--- Report {i+1} ---\nNo text report available for this image.\n\n"
                
        logger.info(f"Retrieved Context Snippet: {context_text[:200]}...")
        
        # Step 2: Generation (This triggers a Cold Swap in MemoryManager)
        model, tokenizer = self.memory_manager.load_medgemma()
        
        prompt = (
            "You are an expert clinical AI assistant. Answer the user's question accurately and concisely, "
            "using ONLY the information provided in the clinical context below.\n\n"
            f"Context:\n{context_text}\n"
            f"Question: {query}\n\n"
            "Provide your clear and direct Answer below. Do NOT output any JSON, bounding boxes, or formatting tags.\n"
            "Answer: "
        )
        
        try:
            inputs = tokenizer(text=prompt, return_tensors="pt").to(model.device)
        except TypeError:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
        logger.info("Generating grounded answer with MedGemma...")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                early_stopping=True,
                do_sample=True,
                temperature=0.2, # Factuality
                top_p=0.9
            )
            
        input_length = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[0][input_length:]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Post-processing cleanup
        if "---" in answer:
            answer = answer.split("---")[0]
        if "[Context]" in answer:
            answer = answer.split("[Context]")[0]
        if "[" in answer:
            answer = answer.split("[")[0]
        if "{" in answer:
            answer = answer.split("{")[0]
        
        return {
            "answer": answer.strip(),
            "retrieved_context": retrieved_docs
        }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rag = ColPaliRAG()
    # rag.build_index(limit=5)
    # print(rag.ask_question("What does the X-ray show regarding the heart size?"))
