import os
import json
import re
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_qa_pairs(text: str) -> list:
    """
    Uses rule-based heuristics to parse a clinical report and generate Q&A pairs
    following the Radiology Assistant guidelines.
    """
    qa_pairs = []
    # Simple sentence splitting
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    
    # Categories based on Radiology Assistant interpretation rules
    categories = {
        "Positioning": {
            "keywords": ["ap", "pa", "lateral", "portable", "upright", "supine", "rotated", "inspiration", "position", "underinflated", "overinflated"],
            "question": "What is the positioning and inspiration quality of the chest X-ray?"
        },
        "Tubes/Lines": {
            "keywords": ["tube", "line", "pacemaker", "wire", "catheter", "pigtail", "support device", "hardware", "et tube", "picc"],
            "question": "Are there any support devices such as tubes, lines, or pacemakers present?"
        },
        "Heart Size": {
            "keywords": ["heart", "cardiomediastinal", "cardiomegaly", "silhouette", "aortic", "mediastinum"],
            "question": "What is the status of the heart size and cardiomediastinal silhouette?"
        },
        "Lung Opacities": {
            "keywords": ["opacity", "consolidation", "effusion", "pneumothorax", "edema", "atelectasis", "clear", "infiltrate", "nodule"],
            "question": "Are there any lung opacities, pleural effusions, or pneumothoraces?"
        }
    }
    
    for cat, info in categories.items():
        matched_sentences = []
        for sentence in sentences:
            if any(kw in sentence.lower() for kw in info["keywords"]):
                matched_sentences.append(sentence)
        
        if matched_sentences:
            answer = " ".join(matched_sentences)
            qa_pairs.append({
                "category": cat,
                "question": info["question"],
                "answer": answer
            })
            
    return qa_pairs

import ast
import pandas as pd

def extract_reports_to_txt(data_dir: str):
    """
    The downloaded dataset contains reports inside CSV files rather than direct .txt files next to the images.
    This helper reads the CSVs and generates the .txt files alongside the .jpgs so the RAG models can find them.
    """
    logger.info("Checking for missing .txt reports...")
    
    # data_dir is .../files/p10. We need to go up to mimic-cxr-dataset
    base_dir = Path(data_dir).parent.parent.parent
    csv_paths = [base_dir / "mimic_cxr_aug_validate.csv", base_dir / "mimic_cxr_aug_train.csv"]
    
    extracted_count = 0
    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
            
        logger.info(f"Extracting texts from {csv_path.name}...")
        try:
            # We chunk the read because train.csv is ~235MB
            for chunk in pd.read_csv(csv_path, chunksize=5000):
                for _, row in chunk.iterrows():
                    try:
                        # Column 3 is usually the list of image paths, Column 8/9 is the English report
                        images_str = row.iloc[3]
                        reports_str = row.iloc[-2]  # Second to last is English, last is translated
                        
                        if pd.isna(images_str) or pd.isna(reports_str):
                            continue
                            
                        images = ast.literal_eval(images_str)
                        reports = ast.literal_eval(reports_str)
                        
                        report_text = reports[0] if isinstance(reports, list) and len(reports) > 0 else str(reports)
                        if not report_text.strip():
                            continue
                            
                        # Write the text to each associated image path
                        for img_rel_path in images:
                            img_full_path = base_dir / "official_data_iccv_final" / img_rel_path
                            if img_full_path.exists():
                                txt_path = img_full_path.with_suffix('.txt')
                                if not txt_path.exists():
                                    with open(txt_path, 'w', encoding='utf-8') as f:
                                        f.write(report_text)
                                    extracted_count += 1
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"Error parsing CSV {csv_path.name}: {e}")
            
    if extracted_count > 0:
        logger.info(f"Successfully extracted {extracted_count} .txt reports from CSV metadata.")
    else:
        logger.info("No new .txt files needed to be extracted.")

def process_dataset(data_dir: str, output_path: str):
    """
    Iterates through the p10 subset, finds all raw .txt reports,
    and synthesizes a structured QA dataset.
    """
    base_path = Path(data_dir)
    
    if not base_path.exists():
        logger.error(f"Data directory {base_path} not found.")
        return

    # STEP 1: Extract missing text files from CSV
    extract_reports_to_txt(data_dir)

    dataset = []
    logger.info(f"Scanning {base_path} for .txt reports...")
    
    report_count = 0
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith('.txt'):
                report_path = Path(root) / file
                
                # Associated image is typically the .jpg with the same prefix
                # or in the same study directory
                image_files = [f for f in os.listdir(root) if f.endswith('.jpg')]
                
                with open(report_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                # Some MIMIC-CXR reports have boilerplate sections. We can parse them broadly.
                qa_pairs = generate_qa_pairs(text)
                
                if qa_pairs:
                    dataset.append({
                        "report_file": str(report_path),
                        "images": [str(Path(root) / img) for img in image_files],
                        "qa_pairs": qa_pairs
                    })
                report_count += 1
                
    logger.info(f"Processed {report_count} reports. Generated QA entries for {len(dataset)} studies.")
    
    # Save the synthesized dataset
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)
        
    logger.info(f"QA dataset saved to {out_file}")

if __name__ == "__main__":
    p10_dir = Path(__file__).parent.parent / "data/mimic-cxr-dataset/official_data_iccv_final/files/p10"
    out_json = Path(__file__).parent.parent / "data/qa_dataset.json"
    process_dataset(str(p10_dir), str(out_json))
