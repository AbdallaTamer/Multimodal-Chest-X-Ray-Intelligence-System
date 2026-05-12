import torch
import logging
import sys
from pathlib import Path
root_dir = Path(__file__).parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from PIL import Image
from typing import List
from utils.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

# Common chest X-ray pathologies for CLIP zero-shot classification
CXR_CONDITIONS = [
    "Normal clear chest x-ray",
    "Properly positioned and inspired chest X-ray",
    "Presence of support devices (tubes, lines, wires, or pacemakers)",
    "Cardiomegaly (enlarged heart)",
    "Pleural Effusion (fluid in lungs)",
    "Pneumonia",
    "Atelectasis (collapsed lung)",
    "No pneumothorax",
    "Pneumothorax",
    "Consolidation",
    "Pulmonary Edema",
    "Lung Opacity or Nodule"
]

class ReportGenerator:
    """
    Handles the Image -> Text report generation pipeline.
    Implements a zero-shot multimodal bridge by using CLIP to extract text features,
    which are then fed into MedGemma to respect the 4GB VRAM Cold Swapping constraints.
    """
    def __init__(self):
        self.memory_manager = MemoryManager()
        
    def _extract_visual_features_with_clip(self, image_path: str) -> List[str]:
        """
        Uses CLIP to perform zero-shot classification on the X-ray to detect likely pathologies.
        This acts as the Vision-Language Bridge.
        """
        image = Image.open(image_path).convert("RGB")
        
        # Load CLIP to GPU (forces unloading of other models)
        model, processor = self.memory_manager.load_clip()
        
        # Prepare text prompts for zero-shot classification
        text_prompts = [f"A chest X-ray showing {condition}" for condition in CXR_CONDITIONS]
        
        inputs = processor(text=text_prompts, images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        logger.info("Extracting visual features using CLIP...")
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            # Convert to probabilities
            probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]
            
        # Get top 3 most likely conditions
        top_k_indices = probs.argsort()[-3:][::-1]
        
        # Filter by a baseline confidence threshold (e.g., 0.1)
        detected_conditions = [CXR_CONDITIONS[i] for i in top_k_indices if probs[i] > 0.1]
        
        if not detected_conditions:
            detected_conditions = ["No obvious severe pathologies detected"]
            
        return detected_conditions

    def generate_report(self, image_path: str) -> dict:
        """
        Full pipeline:
        1. Extract visual observations using CLIP.
        2. Generate structured medical report using MedGemma.
        Returns both features and the report.
        """
        # Step 1: Vision to Text Bridge
        detected_conditions = self._extract_visual_features_with_clip(image_path)
        conditions_text = ", ".join(detected_conditions)
        logger.info(f"CLIP identified visual observations: {conditions_text}")
        
        # Step 2: Language Generation
        # This will automatically unload CLIP and load MedGemma into VRAM
        model, tokenizer = self.memory_manager.load_medgemma()
        
        # Structured Prompting Strategy
        system_prompt = (
            "You are an expert radiologist. Write a concise, professional radiology report based ONLY on the following observations: "
            f"{conditions_text}.\n\n"
            "Provide your response in two sections:\n"
            "Findings: [Detailed description of the observations]\n"
            "Impression: [Summary of the diagnosis]\n\n"
            "CRITICAL: Do NOT output any JSON. Do NOT output bounding boxes. Only output the text report."
        )
        
        # Depending on the AutoProcessor fallback, it might expect 'text=' or just the string
        try:
            inputs = tokenizer(text=system_prompt, return_tensors="pt").to(model.device)
        except TypeError:
            inputs = tokenizer(system_prompt, return_tensors="pt").to(model.device)
            
        logger.info("Generating structured report with MedGemma...")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,      # Strict VRAM constraint
                early_stopping=True,     # Prevent infinite loops
                do_sample=True,          
                temperature=0.3,         # Low temperature for clinical factuality
                top_p=0.9,
                repetition_penalty=1.1   # Reduce redundant phrases
            )
            
        # Decode only the newly generated tokens
        input_length = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[0][input_length:]
        
        report = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Post-processing to clean up MedGemma's fine-tuned JSON/Bounding Box hallucinations
        if "Please provide" in report:
            report = report.split("Please provide")[0]
        if "[" in report:
            report = report.split("[")[0]
        if "{" in report:
            report = report.split("{")[0]
            
        return {
            "visual_features": detected_conditions,
            "report": report.strip()
        }

if __name__ == "__main__":
    # Quick test stub
    logging.basicConfig(level=logging.INFO)
    # generator = ReportGenerator()
    # print(generator.generate_report("path/to/sample.jpg"))
