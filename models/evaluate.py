import os
import json
import logging
import random
import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

# Evaluation metrics
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Pipeline models
from utils.memory_manager import MemoryManager
from models.colpali_rag import ColPaliRAG
from models.clip_baseline import CLIPBaselineRAG
from models.medgemma_gen import ReportGenerator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Evaluator:
    """
    Evaluates the Report Generation and RAG pipelines while respecting the 4GB VRAM constraint.
    It executes tasks in batches (ColPali -> clear -> CLIP -> clear -> MedGemma) to prevent OOM errors.
    """
    def __init__(self, dataset_path: str = "data/qa_dataset.json"):
        self.dataset_path = Path(__file__).parent.parent / dataset_path
        self.results_path = Path(__file__).parent.parent / "data/evaluation_results.json"
        self.memory_manager = MemoryManager()
        
        # Initialize Scorers
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.bleu_smoothing = SmoothingFunction().method1

        # Load Synthesized Dataset
        if self.dataset_path.exists():
            with open(self.dataset_path, 'r', encoding='utf-8') as f:
                self.dataset = json.load(f)
            logger.info(f"Loaded {len(self.dataset)} QA records for evaluation.")
        else:
            logger.error(f"Dataset not found at {self.dataset_path}. Please run generate_qa.py first.")
            self.dataset = []

    def evaluate_retrieval(self, rag_model, sample_qa_pairs, model_name: str) -> dict:
        """ Calculates Top-1 and Top-3 retrieval accuracy based on image filename mapping. """
        top1_correct = 0
        top3_correct = 0
        total = len(sample_qa_pairs)
        
        logger.info(f"Evaluating {model_name} Retrieval on {total} samples...")
        for item in sample_qa_pairs:
            query = item["qa_pair"]["question"]
            ground_truth_image = item["gt_image"]
            gt_name = Path(ground_truth_image).name
            
            try:
                # Retrieve top 3 documents
                retrieved = rag_model.retrieve(query, top_k=3)
                retrieved_images = [Path(doc['image_path']).name for doc in retrieved]
                
                if retrieved_images and gt_name == retrieved_images[0]:
                    top1_correct += 1
                if gt_name in retrieved_images:
                    top3_correct += 1
                    
            except Exception as e:
                logger.error(f"Error during {model_name} retrieval: {e}")
                
        return {
            "Top-1 Accuracy": round(top1_correct / total, 4) if total > 0 else 0.0,
            "Top-3 Accuracy": round(top3_correct / total, 4) if total > 0 else 0.0
        }

    def evaluate_generation(self, report_generator, sample_reports) -> dict:
        """ Calculates BLEU and ROUGE scores for generated medical reports. """
        bleu_scores = []
        rouge1 = []
        rouge2 = []
        rougeL = []
        
        total = len(sample_reports)
        logger.info(f"Evaluating MedGemma Generation on {total} samples...")
        
        for item in sample_reports:
            image_path = item["image_path"]
            ground_truth_report = item["gt_report"]
            
            if not ground_truth_report:
                continue
                
            try:
                # Generate Report
                result = report_generator.generate_report(image_path)
                generated_report = result["report"]
                
                # BLEU Calculation
                ref_tokens = ground_truth_report.lower().split()
                gen_tokens = generated_report.lower().split()
                bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=self.bleu_smoothing)
                bleu_scores.append(bleu)
                
                # ROUGE Calculation
                scores = self.rouge_scorer.score(ground_truth_report, generated_report)
                rouge1.append(scores['rouge1'].fmeasure)
                rouge2.append(scores['rouge2'].fmeasure)
                rougeL.append(scores['rougeL'].fmeasure)
                
            except Exception as e:
                logger.error(f"Error during MedGemma generation: {e}")
                
        num_valid = len(bleu_scores)
        return {
            "BLEU": round(sum(bleu_scores) / num_valid, 4) if num_valid > 0 else 0.0,
            "ROUGE-1": round(sum(rouge1) / num_valid, 4) if num_valid > 0 else 0.0,
            "ROUGE-2": round(sum(rouge2) / num_valid, 4) if num_valid > 0 else 0.0,
            "ROUGE-L": round(sum(rougeL) / num_valid, 4) if num_valid > 0 else 0.0
        }

    def run_evaluation(self, sample_size: int = 10):
        if not self.dataset:
            return
            
        # Ensure reproducible sample selection
        random.seed(42)
        sample_data = random.sample(self.dataset, min(sample_size, len(self.dataset)))
        
        # Flatten dataset for evaluating Retrieval vs Generation
        qa_sample = []
        gen_sample = []
        
        for entry in sample_data:
            if not entry.get("images"):
                continue
                
            # Assume 1st image represents the study
            image_path = entry["images"][0]
            report_path = entry["report_file"]
            
            try:
                with open(report_path, 'r', encoding='utf-8') as f:
                    gt_report = f.read()
            except Exception:
                gt_report = ""
                
            gen_sample.append({
                "image_path": image_path,
                "gt_report": gt_report
            })
            
            # Use one QA pair per study for retrieval evaluation
            if entry.get("qa_pairs"):
                qa_sample.append({
                    "qa_pair": entry["qa_pairs"][0],
                    "gt_image": image_path
                })
                
        metrics = {"Sample_Size": sample_size}
        
        # ---------------------------------------------------------
        # 1. ColPali Retrieval Evaluation
        # ---------------------------------------------------------
        colpali_rag = ColPaliRAG()
        try:
            # Quick check if index exists
            colpali_rag.retrieve("test", top_k=1)
            metrics["ColPali_RAG"] = self.evaluate_retrieval(colpali_rag, qa_sample, "ColPali")
        except Exception as e:
            logger.warning(f"Skipping ColPali evaluation: {e}")
            metrics["ColPali_RAG"] = "Index missing or failed"
            
        self.memory_manager.unload_all() # Force VRAM clear
        
        # ---------------------------------------------------------
        # 2. CLIP Baseline Retrieval Evaluation
        # ---------------------------------------------------------
        clip_rag = CLIPBaselineRAG()
        try:
            clip_rag.retrieve("test", top_k=1)
            metrics["CLIP_Baseline_RAG"] = self.evaluate_retrieval(clip_rag, qa_sample, "CLIP Baseline")
        except Exception as e:
            logger.warning(f"Skipping CLIP evaluation: {e}")
            metrics["CLIP_Baseline_RAG"] = "Index missing or failed"
            
        self.memory_manager.unload_all() # Force VRAM clear
        
        # ---------------------------------------------------------
        # 3. MedGemma Report Generation Evaluation
        # ---------------------------------------------------------
        report_generator = ReportGenerator()
        metrics["MedGemma_Generation"] = self.evaluate_generation(report_generator, gen_sample)
        
        self.memory_manager.unload_all() # Final VRAM clear
        
        # ---------------------------------------------------------
        # Save and Print Results
        # ---------------------------------------------------------
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.results_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)
            
        logger.info("\n========== EVALUATION RESULTS ==========")
        print(json.dumps(metrics, indent=4))
        logger.info(f"Results successfully saved to {self.results_path}")

if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.run_evaluation(sample_size=10)
