import os
import json
import logging
from pathlib import Path

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_kaggle_credentials():
    """
    Sets up the kaggle.json file required by the Kaggle API.
    Places it in the ~/.kaggle/ directory as required by the library.
    """
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_file = kaggle_dir / 'kaggle.json'
    
    # Credentials provided by the user
    credentials = {
        "username": "abdallatamer",
        "key": "45ef7922b76ceb58eede1cd36e594026"
    }
    
    # Create directory if it doesn't exist
    if not kaggle_dir.exists():
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {kaggle_dir}")
        
    # Write credentials to kaggle.json
    with open(kaggle_file, 'w') as f:
        json.dump(credentials, f)
        
    # Set proper file permissions (Read/Write for owner only)
    os.chmod(kaggle_file, 0o600)
    logger.info(f"Successfully configured Kaggle credentials at {kaggle_file}")
    
    # Inject into environment variables so the Kaggle library picks them up immediately
    os.environ['KAGGLE_USERNAME'] = credentials['username']
    os.environ['KAGGLE_KEY'] = credentials['key']

def download_p10_subset():
    """
    Downloads the MIMIC-CXR dataset using the official Kaggle API.
    Targets the specific dataset provided in the assignment prompt.
    """
    # Import kaggle AFTER environment variables are set
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except Exception as e:
        logger.error(f"Failed to authenticate with Kaggle API: {e}")
        return

    dataset_identifier = "simhadrisadaram/mimic-cxr-dataset" 
    
    # We download into data/mimic-cxr-dataset to match the path our RAG models expect
    data_dir = Path(__file__).parent.parent / "data" / "mimic-cxr-dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting download of MIMIC-CXR from {dataset_identifier} into {data_dir}... (This may take a while)")
    
    try:
        api.dataset_download_files(dataset_identifier, path=str(data_dir), unzip=True)
        logger.info("Download and extraction completed successfully.")
        
        # Verify the target p10 directory structure
        p10_path = data_dir / "official_data_iccv_final" / "files" / "p10"
        if p10_path.exists():
            logger.info(f"Verified p10 subset exists at: {p10_path}")
        else:
            logger.warning(f"Could not verify p10 subset at expected path: {p10_path}. Please check the downloaded structure.")
        
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")

if __name__ == "__main__":
    setup_kaggle_credentials()
    download_p10_subset()
