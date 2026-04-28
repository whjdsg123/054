import numpy as np
import cv2
from typing import Tuple, Optional
from config import Config


class ImagePreprocessor:
    def __init__(
        self,
        image_size: Tuple[int, int] = Config.IMAGE_SIZE,
        input_channels: int = Config.INPUT_CHANNELS
    ):
        self.image_size = image_size
        self.input_channels = input_channels
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        return image.astype(np.float32) / 255.0
    
    def denormalize(self, image: np.ndarray) -> np.ndarray:
        return (image * 255).astype(np.uint8)
    
    def resize(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        interpolation: str = 'bilinear'
    ) -> np.ndarray:
        target_size = target_size or self.image_size
        
        if interpolation == 'bilinear':
            interp = cv2.INTER_LINEAR
        elif interpolation == 'nearest':
            interp = cv2.INTER_NEAREST
        else:
            interp = cv2.INTER_LINEAR
        
        return cv2.resize(image, target_size, interpolation=interp)
    
    def to_tensor(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        elif len(image.shape) == 3 and image.shape[2] == 3 and self.input_channels == 1:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            image = np.expand_dims(image, axis=-1)
        elif len(image.shape) == 3 and image.shape[2] == 1 and self.input_channels == 3:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        return image
    
    def add_batch_dimension(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return np.expand_dims(image, axis=0)
        return image
    
    def preprocess_for_prediction(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        original_shape = image.shape[:2]
        
        image = self.to_tensor(image)
        image = self.normalize(image)
        image = self.resize(image)
        image = self.add_batch_dimension(image)
        
        return image, original_shape
    
    def postprocess_prediction(
        self,
        prediction: np.ndarray,
        original_shape: Tuple[int, int],
        threshold: float = 0.5
    ) -> np.ndarray:
        if len(prediction.shape) == 4:
            prediction = prediction[0]
        
        if prediction.shape[-1] == 1:
            prediction = prediction[..., 0]
        elif prediction.shape[-1] == 2:
            prediction = prediction[..., 1]
        
        prediction = (prediction > threshold).astype(np.uint8) * 255
        prediction = self.resize(prediction, original_shape, interpolation='nearest')
        
        return prediction
    
    def read_tif(self, filepath: str) -> np.ndarray:
        image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"无法读取图像: {filepath}")
        
        if len(image.shape) == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            elif image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        return image
    
    def read_image(self, filepath: str) -> np.ndarray:
        ext = filepath.split('.')[-1].lower()
        if ext in ['tif', 'tiff']:
            return self.read_tif(filepath)
        else:
            image = cv2.imread(filepath)
            if image is None:
                raise ValueError(f"无法读取图像: {filepath}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    def save_image(self, filepath: str, image: np.ndarray):
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filepath, image)
    
    def overlay_mask(
        self,
        original_image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        if len(original_image.shape) == 2:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
        
        overlay = original_image.copy()
        
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        color_mask = np.zeros_like(original_image)
        color_mask[binary_mask == 1] = color
        
        cv2.addWeighted(color_mask, alpha, overlay, 1 - alpha, 0, overlay)
        
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        
        return overlay


def calculate_building_area(
    mask: np.ndarray,
    pixel_resolution: float = Config.SPATIAL_RESOLUTION
) -> float:
    binary_mask = (mask > 127).astype(np.uint8)
    pixel_count = np.sum(binary_mask)
    area = pixel_count * (pixel_resolution ** 2)
    return area


def calculate_building_count(mask: np.ndarray) -> int:
    binary_mask = (mask > 127).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(binary_mask)
    return num_labels - 1
