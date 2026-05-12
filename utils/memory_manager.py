import torch
import gc
import logging
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
from typing import Tuple, Any

logger = logging.getLogger(__name__)

import importlib.util

def get_attention_implementation() -> str:
    """
    Attempts to use flash_attention_2 if available. 
    Falls back to sdpa (Scaled Dot-Product Attention) which is native to PyTorch 2.0+
    to prevent crashes on Windows environments where flash-attn is often problematic.
    """
    if importlib.util.find_spec("flash_attn") is not None:
        logger.info("Flash attention found. Using 'flash_attention_2'.")
        return "flash_attention_2"
    else:
        logger.info("Flash attention not found. Falling back to native 'sdpa'.")
        return "sdpa"

class MemoryManager:
    """
    Singleton class to handle Cold Swapping of models in a strict 4GB VRAM environment.
    Ensures that only one model is on the GPU at any given time.
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MemoryManager, cls).__new__(cls)
            cls._instance.active_model_name = None
            
            # Model references
            cls._instance.medgemma_model = None
            cls._instance.medgemma_processor = None
            
            cls._instance.colpali_model = None
            cls._instance.colpali_processor = None
            
            cls._instance.clip_model = None
            cls._instance.clip_processor = None
            
        # Common Quantization Config for 4GB VRAM
            cls._instance.quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        return cls._instance

    def _clear_vram(self):
        """Forcefully clears VRAM before loading a new model."""
        logger.info(f"Clearing VRAM. Current active model: {self.active_model_name}")
        
        # If models are loaded using bitsandbytes, they are fundamentally attached to CUDA.
        # Moving a bnb 4-bit model back and forth to CPU is officially not supported well.
        # However, we attempt to move to CPU and delete references if needed, 
        # or we just rely on deleting the active model to free VRAM.
        
        if self.active_model_name == 'medgemma' and self.medgemma_model is not None:
            # We must delete the model entirely to free 4-bit VRAM cleanly
            del self.medgemma_model
            self.medgemma_model = None
            
        elif self.active_model_name == 'colpali' and self.colpali_model is not None:
            del self.colpali_model
            self.colpali_model = None
            
        elif self.active_model_name == 'clip' and self.clip_model is not None:
            self.clip_model.to('cpu')
            # For non-quantized models, we can keep them in RAM
            
        self.active_model_name = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("VRAM cleared.")

    def load_medgemma(self) -> Tuple[Any, Any]:
        """Loads MedGemma into VRAM after clearing existing models."""
        if self.active_model_name == 'medgemma' and self.medgemma_model is not None:
            return self.medgemma_model, self.medgemma_processor
            
        self._clear_vram()
        logger.info("Loading MedGemma to GPU...")
        
        model_id = "google/medgemma-1.5-4b-it"
        
        if self.medgemma_processor is None:
            self.medgemma_processor = AutoProcessor.from_pretrained(model_id)
            
        self.medgemma_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=self.quantization_config,
            device_map={"": 0},
            attn_implementation=get_attention_implementation()
        )
        
        self.active_model_name = 'medgemma'
        logger.info("MedGemma successfully loaded to GPU.")
        return self.medgemma_model, self.medgemma_processor
        
    def load_colpali(self) -> Tuple[Any, Any]:
        """Loads ColPali into VRAM after clearing existing models."""
        if self.active_model_name == 'colpali' and self.colpali_model is not None:
            return self.colpali_model, self.colpali_processor
            
        self._clear_vram()
        logger.info("Loading ColPali to GPU...")
        
        from colpali_engine.models import ColPali, ColPaliProcessor
        from transformers import AutoTokenizer, SiglipImageProcessor, AutoConfig
        from transformers.models.paligemma.modeling_paligemma import PaliGemmaForConditionalGeneration
        
        model_id = "vidore/colpali" # ColPali uses a specific ViT + LLM setup
        
        if self.colpali_processor is None:
            # Manually instantiate to bypass the image_seq_length bug in transformers 5.8
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            image_processor = SiglipImageProcessor.from_pretrained(model_id)
            if not hasattr(image_processor, "image_seq_length"):
                image_processor.image_seq_length = 1024
            self.colpali_processor = ColPaliProcessor(image_processor=image_processor, tokenizer=tokenizer)
            self.colpali_processor.tokenizer = tokenizer
            self.colpali_processor.image_processor = image_processor
            
        import os, json, safetensors.torch
        from huggingface_hub import hf_hub_download
        
        base_dir = "vidore-patched-base"
        adapter_dir = "vidore-patched-adapter"
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(adapter_dir, exist_ok=True)
        
        # 1. Patch Base Model
        if not os.path.exists(os.path.join(base_dir, "model.safetensors.index.json")):
            logger.info("Patching Base Model Architecture to match Transformers 5.8...")
            config = AutoConfig.from_pretrained('vidore/colpaligemma-3b-mix-448-base')
            config.save_pretrained(base_dir)

            index_path = hf_hub_download('vidore/colpaligemma-3b-mix-448-base', 'model.safetensors.index.json')
            with open(index_path, 'r') as f:
                index = json.load(f)

            new_weight_map = {}
            shard_files = set(index['weight_map'].values())
            
            for shard_file in shard_files:
                logger.info(f"Patching shard {shard_file}...")
                shard_path = hf_hub_download('vidore/colpaligemma-3b-mix-448-base', shard_file)
                tensors = safetensors.torch.load_file(shard_path)
                
                new_tensors = {}
                for k, v in tensors.items():
                    new_k = k.replace("model.vision_tower.vision_model.", "model.model.vision_tower.")
                    new_k = new_k.replace("model.language_model.model.", "model.model.language_model.")
                    new_tensors[new_k] = v
                    new_weight_map[new_k] = shard_file
                    
                safetensors.torch.save_file(new_tensors, os.path.join(base_dir, shard_file))

            index['weight_map'] = new_weight_map
            with open(os.path.join(base_dir, 'model.safetensors.index.json'), 'w') as f:
                json.dump(index, f, indent=2)
                
        # 2. Patch PEFT Adapter
        if not os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors")):
            logger.info("Patching PEFT Adapter Architecture to match Transformers 5.8...")
            config_path = hf_hub_download('vidore/colpali', 'adapter_config.json')
            with open(config_path, 'r') as f:
                adapter_config = json.load(f)
            adapter_config["base_model_name_or_path"] = base_dir
            with open(os.path.join(adapter_dir, 'adapter_config.json'), 'w') as f:
                json.dump(adapter_config, f, indent=2)

            adapter_weights_path = hf_hub_download('vidore/colpali', 'adapter_model.safetensors')
            tensors = safetensors.torch.load_file(adapter_weights_path)
            
            new_tensors = {}
            for k, v in tensors.items():
                new_k = k.replace("vision_tower.vision_model.", "vision_tower.")
                new_k = new_k.replace("language_model.model.", "language_model.")
                new_tensors[new_k] = v
                
            safetensors.torch.save_file(new_tensors, os.path.join(adapter_dir, "adapter_model.safetensors"))

        # Monkey patch PaliGemmaForConditionalGeneration to fix breaking change in transformers 5.8+
        if not hasattr(PaliGemmaForConditionalGeneration, "language_model"):
            PaliGemmaForConditionalGeneration.language_model = property(lambda self: self.model.language_model)
            
        def bypass_init_weights(self, *args, **kwargs):
            pass
            
        def patched_colpali_tie_weights(self, *args, **kwargs):
            return self.model.language_model.tie_weights(*args, **kwargs)

        PaliGemmaForConditionalGeneration.init_weights = bypass_init_weights
        ColPali.init_weights = bypass_init_weights
        ColPali.tie_weights = patched_colpali_tie_weights

        config = AutoConfig.from_pretrained(base_dir)

        self.colpali_model = ColPali.from_pretrained(
            base_dir,
            config=config,
            quantization_config=self.quantization_config,
            device_map={"": 0},
            attn_implementation=get_attention_implementation()
        )
        self.colpali_model.load_adapter(adapter_dir)
        
        self.active_model_name = 'colpali'
        logger.info("ColPali successfully loaded to GPU.")
        return self.colpali_model, self.colpali_processor

    def load_clip(self) -> Tuple[Any, Any]:
        """Loads the CLIP baseline to GPU."""
        if self.active_model_name == 'clip' and self.clip_model is not None:
            self.clip_model.to('cuda')
            self.active_model_name = 'clip'
            return self.clip_model, self.clip_processor
            
        self._clear_vram()
        logger.info("Loading CLIP to GPU...")
        
        from transformers import CLIPModel, CLIPProcessor
        model_id = "openai/clip-vit-base-patch32"
        
        if self.clip_processor is None:
            self.clip_processor = CLIPProcessor.from_pretrained(model_id)
            
        if self.clip_model is None:
            self.clip_model = CLIPModel.from_pretrained(model_id)
            
        self.clip_model.to('cuda')
        self.active_model_name = 'clip'
        logger.info("CLIP successfully loaded to GPU.")
        return self.clip_model, self.clip_processor

    def unload_all(self):
        """Completely clears all models from VRAM and RAM."""
        self._clear_vram()
        self.medgemma_processor = None
        self.colpali_processor = None
        self.clip_model = None
        self.clip_processor = None
        gc.collect()
        logger.info("All models unloaded completely.")
