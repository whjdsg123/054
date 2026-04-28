import os
from typing import Dict, Any, Optional

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    DATASET_DIR = os.path.join(DATA_DIR, 'dataset')
    TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
    VAL_DIR = os.path.join(DATASET_DIR, 'val')
    TEST_DIR = os.path.join(DATASET_DIR, 'test')
    
    UPLOAD_DIR = os.path.join(DATA_DIR, 'uploads')
    RESULT_DIR = os.path.join(DATA_DIR, 'results')
    TEMP_DIR = os.path.join(DATA_DIR, 'temp')
    
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    SAVED_MODELS_DIR = os.path.join(MODELS_DIR, 'saved')
    
    IMAGE_SIZE = (256, 256)
    INPUT_CHANNELS = 3
    MAX_BANDS = 8
    NUM_CLASSES = 1
    
    BATCH_SIZE = 8
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    VALIDATION_SPLIT = 0.2
    
    SPATIAL_RESOLUTION = 1.0
    
    MODEL_TYPES = ['unet', 'unet++']
    DEFAULT_MODEL_TYPE = 'unet'
    
    CURRENT_MODEL: Optional[str] = None
    MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {}
    
    ALLOWED_EXTENSIONS = {'tif', 'tiff', 'jpg', 'jpeg', 'png'}
    ALLOWED_EXTENSIONS_MULTISPECTRAL = {'tif', 'tiff'}
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024
    
    SECRET_KEY = 'building-segmentation-secret-key-2024'
    
    UNET_PP_WEIGHTS = [0.2, 0.2, 0.2, 0.4]
    UNET_PP_LOSS_TYPE = 'bce_dice'
    
    POSTPROCESSING = {
        'apply_morphology': True,
        'kernel_size': 3,
        'min_object_size': 100,
        'fill_holes': True
    }
    
    @classmethod
    def create_directories(cls):
        directories = [
            cls.DATA_DIR,
            cls.DATASET_DIR,
            cls.TRAIN_DIR,
            cls.VAL_DIR,
            cls.TEST_DIR,
            cls.UPLOAD_DIR,
            cls.RESULT_DIR,
            cls.TEMP_DIR,
            cls.MODELS_DIR,
            cls.SAVED_MODELS_DIR,
            os.path.join(cls.TRAIN_DIR, 'images'),
            os.path.join(cls.TRAIN_DIR, 'masks'),
            os.path.join(cls.VAL_DIR, 'images'),
            os.path.join(cls.VAL_DIR, 'masks'),
            os.path.join(cls.TEST_DIR, 'images'),
            os.path.join(cls.TEST_DIR, 'masks'),
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def register_model(cls, model_name: str, model_path: str, model_type: str, **kwargs):
        cls.MODEL_CONFIGS[model_name] = {
            'path': model_path,
            'type': model_type,
            **kwargs
        }
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, Any]]:
        if not cls.MODEL_CONFIGS:
            import glob
            model_files = glob.glob(os.path.join(cls.SAVED_MODELS_DIR, '*.h5'))
            for model_path in model_files:
                model_name = os.path.basename(model_path)
                model_type = 'unet++' if 'unet++' in model_name.lower() or 'unet_plus' in model_name.lower() else 'unet'
                cls.register_model(model_name, model_path, model_type)
        
        return cls.MODEL_CONFIGS
    
    @classmethod
    def set_current_model(cls, model_name: str):
        if model_name in cls.MODEL_CONFIGS:
            cls.CURRENT_MODEL = model_name
            return True
        return False
    
    @classmethod
    def get_current_model_config(cls) -> Optional[Dict[str, Any]]:
        if cls.CURRENT_MODEL and cls.CURRENT_MODEL in cls.MODEL_CONFIGS:
            return cls.MODEL_CONFIGS[cls.CURRENT_MODEL]
        return None
