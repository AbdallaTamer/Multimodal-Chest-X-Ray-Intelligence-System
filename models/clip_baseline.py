import os
import json
import torch
import logging
import numpy as np
import torch.nn.functional as F
import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from PIL import Image
from typing import List, Dict
from utils.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

class CLIPBaselineRAG:
    """
    Handles the Secondary Baseline Retrieval-Augmented Generation pipeline.
    Uses CLIP for standard single-vector embedding and Cosine Similarity retrieval.
    MedGemma is used for the final generation step.
    """
    def __init__(self, data_dir: str = "data/mimic-cxr-dataset/official_data_iccv_final/files/p10"):
        self.data_dir = Path(data_dir)
        self.memory_manager = MemoryManager()
        
        self.index_path = Path(__file__).parent.parent / "data" / "clip_index.pt"
        self.metadata_path = Path(__file__).parent.parent / "data" / "clip_metadata.json"
        
        # Single-vector embeddings for Cosine Similarity
        self.embeddings_cpu = None # Will be a 2D tensor [N_Docs, Embed_Dim]
        self.metadata = []

    def _load_index(self) -> bool:
        if self.index_path.exists() and self.metadata_path.exists():
            logger.info("Loading existing CLIP index from disk into System RAM...")
            self.embeddings_cpu = torch.load(self.index_path)
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
            return True
        return False

    def build_index(self, limit: int = 5):
        """
        Extracts single-vector image features using CLIP.
        """
        if self._load_index():
            logger.info("CLIP Index already exists. Skipping build.")
            return

        if not self.data_dir.exists():
            logger.error(f"Data directory not found: {self.data_dir}")
            return

        logger.info("Building CLIP index... (Batch Size: 1)")
        model, processor = self.memory_manager.load_clip()
        
        count = 0
        embeddings_list = []
        
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.jpg'):
                    if limit and count >= limit:
                        break
                        
                    image_path = Path(root) / file
                    report_path = image_path.with_suffix('.txt')
                    
                    try:
                        image = Image.open(image_path).convert("RGB")
                        
                        inputs = processor(images=image, return_tensors="pt").to(model.device)
                        
                        with torch.no_grad():
                            # Extract normalized image features
                            image_features = model.get_image_features(**inputs)
                            if hasattr(image_features, "pooler_output"):
                                image_features = image_features.pooler_output
                            elif hasattr(image_features, "last_hidden_state"):
                                image_features = image_features.last_hidden_state
                            
                            image_features = F.normalize(image_features, p=2, dim=-1)
                        
                        # Move to CPU
                        emb_cpu = image_features.cpu().squeeze(0)
                        embeddings_list.append(emb_cpu)
                        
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
                
        # Stack embeddings into a single 2D tensor [N_Docs, Dim]
        self.embeddings_cpu = torch.stack(embeddings_list)
        
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.embeddings_cpu, self.index_path)
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f)
            
        logger.info(f"Successfully indexed {len(self.metadata)} images using CLIP.")

    def _score_cosine(self, query_emb: torch.Tensor) -> torch.Tensor:
        """
        Computes standard Cosine Similarity.
        """
        # query_emb: [Embed_Dim]
        query_emb = F.normalize(query_emb.to(torch.float32), p=2, dim=-1)
        # self.embeddings_cpu is already normalized
        doc_embs = self.embeddings_cpu.to(torch.float32)
        
        # Dot product
        scores = torch.matmul(doc_embs, query_emb)
        return scores

    def retrieve(self, query: str, top_k: int = 1) -> List[Dict]:
        """
        Retrieves top K documents using CLIP text embeddings and Cosine Similarity.
        """
        if self.embeddings_cpu is None:
            if not self._load_index():
                raise ValueError("CLIP Index not found. Please run build_index() first.")
                
        model, processor = self.memory_manager.load_clip()
        
        logger.info(f"Retrieving context for query: '{query}'")
        inputs = processor(text=query, return_tensors="pt", padding=True).to(model.device)
        
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            if hasattr(text_features, "pooler_output"):
                text_features = text_features.pooler_output
            elif hasattr(text_features, "last_hidden_state"):
                text_features = text_features.last_hidden_state
                
            text_features = F.normalize(text_features, p=2, dim=-1).cpu().squeeze(0)
            
        scores = self._score_cosine(text_features)
        
        # Get top K indices
        top_indices = torch.argsort(scores, descending=True)[:top_k].numpy()
        
        results = []
        for idx in top_indices:
            results.append(self.metadata[idx])
            
        return results

    def ask_question(self, query: str, top_k: int = 1) -> dict:
        """
        Baseline RAG pipeline: 
        1. Retrieve context using CLIP.
        2. Unload CLIP, load MedGemma.
        3. Generate answer using MedGemma.
        """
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
        
        # Cold Swap to MedGemma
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
            
        logger.info("Generating grounded answer with MedGemma (Baseline RAG)...")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                early_stopping=True,
                do_sample=True,
                temperature=0.2,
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
    # rag = CLIPBaselineRAG()
    # rag.build_index(limit=5)
    # print(rag.ask_question("What does the X-ray show regarding the heart size?"))
