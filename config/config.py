import os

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
    NUM_CLASSES = 1
    
    BATCH_SIZE = 8
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    VALIDATION_SPLIT = 0.2
    
    SPATIAL_RESOLUTION = 1.0
    
    ALLOWED_EXTENSIONS = {'tif', 'tiff', 'jpg', 'jpeg', 'png'}
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024
    
    SECRET_KEY = 'building-segmentation-secret-key-2024'
    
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
