import numpy as np
import cv2
from typing import Tuple, List, Optional, Dict, Any
import os


class MultispectralImageProcessor:
    def __init__(
        self,
        image_size: Tuple[int, int] = (256, 256),
        max_bands: int = 8
    ):
        self.image_size = image_size
        self.max_bands = max_bands
    
    def read_multispectral_tif(
        self,
        filepath: str,
        selected_bands: Optional[List[int]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        try:
            import rasterio
            with rasterio.open(filepath) as src:
                metadata = {
                    'width': src.width,
                    'height': src.height,
                    'count': src.count,
                    'crs': str(src.crs) if src.crs else None,
                    'transform': src.transform if src.transform else None,
                    'resolution': (src.res[0], src.res[1]) if src.res else None,
                    'bounds': src.bounds if src.bounds else None,
                    'dtypes': src.dtypes,
                }
                
                if selected_bands is None:
                    selected_bands = list(range(1, min(src.count + 1, self.max_bands + 1)))
                else:
                    selected_bands = [b for b in selected_bands if 1 <= b <= src.count]
                
                image_data = []
                for band in selected_bands:
                    band_data = src.read(band)
                    image_data.append(band_data)
                
                image = np.stack(image_data, axis=-1)
                
                metadata['selected_bands'] = selected_bands
                metadata['num_bands'] = len(selected_bands)
                
                return image, metadata
        
        except ImportError:
            return self._read_with_cv2(filepath, selected_bands)
    
    def _read_with_cv2(
        self,
        filepath: str,
        selected_bands: Optional[List[int]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        
        if image is None:
            raise ValueError(f"无法读取图像: {filepath}")
        
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        num_bands = image.shape[2] if len(image.shape) == 3 else 1
        
        if selected_bands is not None:
            selected_bands = [b - 1 for b in selected_bands if 0 <= b - 1 < num_bands]
            if selected_bands:
                image = image[..., selected_bands]
        
        metadata = {
            'width': image.shape[1],
            'height': image.shape[0],
            'count': num_bands,
            'crs': None,
            'transform': None,
            'resolution': None,
            'selected_bands': selected_bands,
            'num_bands': image.shape[2] if len(image.shape) == 3 else 1,
            'reader': 'opencv'
        }
        
        return image, metadata
    
    def preprocess_multispectral(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        standardize: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        target_size = target_size or self.image_size
        original_shape = image.shape[:2]
        
        resized = self.resize_multispectral(image, target_size)
        
        preprocess_info = {
            'original_shape': original_shape,
            'target_size': target_size,
            'normalized': False,
            'standardized': False,
            'min_values': None,
            'max_values': None,
            'mean_values': None,
            'std_values': None
        }
        
        if normalize:
            resized, norm_info = self.normalize_multispectral(resized)
            preprocess_info['normalized'] = True
            preprocess_info['min_values'] = norm_info.get('min')
            preprocess_info['max_values'] = norm_info.get('max')
        
        if standardize:
            resized, std_info = self.standardize_multispectral(resized)
            preprocess_info['standardized'] = True
            preprocess_info['mean_values'] = std_info.get('mean')
            preprocess_info['std_values'] = std_info.get('std')
        
        return resized, preprocess_info
    
    def resize_multispectral(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int],
        interpolation: str = 'bilinear'
    ) -> np.ndarray:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        if interpolation == 'bilinear':
            interp = cv2.INTER_LINEAR
        elif interpolation == 'nearest':
            interp = cv2.INTER_NEAREST
        elif interpolation == 'cubic':
            interp = cv2.INTER_CUBIC
        else:
            interp = cv2.INTER_LINEAR
        
        resized_bands = []
        for band in range(image.shape[2]):
            band_data = image[..., band]
            resized = cv2.resize(band_data, target_size, interpolation=interp)
            resized_bands.append(resized)
        
        return np.stack(resized_bands, axis=-1)
    
    def normalize_multispectral(
        self,
        image: np.ndarray,
        method: str = 'minmax',
        per_band: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        info = {}
        
        if method == 'minmax':
            if per_band:
                normalized = np.zeros_like(image, dtype=np.float32)
                mins = []
                maxs = []
                
                for band in range(image.shape[2]):
                    band_data = image[..., band].astype(np.float32)
                    min_val = np.min(band_data)
                    max_val = np.max(band_data)
                    
                    mins.append(min_val)
                    maxs.append(max_val)
                    
                    if max_val > min_val:
                        normalized[..., band] = (band_data - min_val) / (max_val - min_val)
                    else:
                        normalized[..., band] = band_data
                
                info['min'] = mins
                info['max'] = maxs
            else:
                image_flat = image.astype(np.float32)
                min_val = np.min(image_flat)
                max_val = np.max(image_flat)
                
                if max_val > min_val:
                    normalized = (image_flat - min_val) / (max_val - min_val)
                else:
                    normalized = image_flat
                
                info['min'] = min_val
                info['max'] = max_val
        
        elif method == 'percentile':
            normalized = np.zeros_like(image, dtype=np.float32)
            mins = []
            maxs = []
            
            for band in range(image.shape[2]):
                band_data = image[..., band].astype(np.float32)
                min_val = np.percentile(band_data, 2)
                max_val = np.percentile(band_data, 98)
                
                mins.append(min_val)
                maxs.append(max_val)
                
                band_clipped = np.clip(band_data, min_val, max_val)
                if max_val > min_val:
                    normalized[..., band] = (band_clipped - min_val) / (max_val - min_val)
                else:
                    normalized[..., band] = band_clipped / 255.0
            
            info['min'] = mins
            info['max'] = maxs
        
        else:
            normalized = image.astype(np.float32) / 255.0
        
        return normalized, info
    
    def standardize_multispectral(
        self,
        image: np.ndarray,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        info = {}
        
        if mean is None or std is None:
            mean = np.mean(image, axis=(0, 1))
            std = np.std(image, axis=(0, 1))
        
        info['mean'] = mean
        info['std'] = std
        
        std_safe = np.where(std == 0, 1.0, std)
        standardized = (image - mean) / std_safe
        
        return standardized, info
    
    def create_rgb_composite(
        self,
        image: np.ndarray,
        rgb_bands: Tuple[int, int, int] = (0, 1, 2),
        normalize: bool = True
    ) -> np.ndarray:
        if len(image.shape) == 2:
            image = np.stack([image, image, image], axis=-1)
        
        num_bands = image.shape[2]
        
        r_band = min(rgb_bands[0], num_bands - 1)
        g_band = min(rgb_bands[1], num_bands - 1)
        b_band = min(rgb_bands[2], num_bands - 1)
        
        rgb = np.stack([
            image[..., r_band],
            image[..., g_band],
            image[..., b_band]
        ], axis=-1)
        
        if normalize:
            rgb = rgb.astype(np.float32)
            for band in range(3):
                band_data = rgb[..., band]
                min_val = np.min(band_data)
                max_val = np.max(band_data)
                if max_val > min_val:
                    rgb[..., band] = (band_data - min_val) / (max_val - min_val) * 255.0
            rgb = rgb.astype(np.uint8)
        
        return rgb
    
    def calculate_ndvi(
        self,
        image: np.ndarray,
        red_band: int = 2,
        nir_band: int = 3
    ) -> np.ndarray:
        if len(image.shape) == 2 or image.shape[2] < max(red_band, nir_band) + 1:
            raise ValueError(f"图像波段数不足，需要至少 {max(red_band, nir_band) + 1} 个波段")
        
        red = image[..., red_band].astype(np.float32)
        nir = image[..., nir_band].astype(np.float32)
        
        ndvi = (nir - red) / (nir + red + 1e-10)
        
        return ndvi
    
    def calculate_ndwi(
        self,
        image: np.ndarray,
        green_band: int = 1,
        nir_band: int = 3
    ) -> np.ndarray:
        if len(image.shape) == 2 or image.shape[2] < max(green_band, nir_band) + 1:
            raise ValueError(f"图像波段数不足，需要至少 {max(green_band, nir_band) + 1} 个波段")
        
        green = image[..., green_band].astype(np.float32)
        nir = image[..., nir_band].astype(np.float32)
        
        ndwi = (green - nir) / (green + nir + 1e-10)
        
        return ndwi
    
    def band_selection(
        self,
        image: np.ndarray,
        bands: List[int]
    ) -> np.ndarray:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        num_bands = image.shape[2]
        valid_bands = [b for b in bands if 0 <= b < num_bands]
        
        if not valid_bands:
            raise ValueError("没有有效的波段索引")
        
        return image[..., valid_bands]
    
    def get_band_statistics(
        self,
        image: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        stats = {}
        
        for band in range(image.shape[2]):
            band_data = image[..., band]
            stats[f'band_{band}'] = {
                'min': float(np.min(band_data)),
                'max': float(np.max(band_data)),
                'mean': float(np.mean(band_data)),
                'std': float(np.std(band_data)),
                'median': float(np.median(band_data)),
                'percentile_25': float(np.percentile(band_data, 25)),
                'percentile_75': float(np.percentile(band_data, 75))
            }
        
        return stats


def is_multispectral_file(filepath: str) -> bool:
    ext = os.path.splitext(filepath)[1].lower().lstrip('.')
    multispectral_exts = {'tif', 'tiff'}
    return ext in multispectral_exts


def get_supported_band_combinations() -> Dict[str, Dict[str, Any]]:
    return {
        'rgb': {
            'name': 'RGB真彩色',
            'bands': [0, 1, 2],
            'description': '使用前3个波段创建RGB图像'
        },
        'false_color': {
            'name': '假彩色合成',
            'bands': [3, 0, 1],
            'description': 'NIR-RED-GREEN假彩色，突出植被'
        },
        'swir': {
            'name': 'SWIR合成',
            'bands': [4, 3, 1],
            'description': 'SWIR-NIR-GREEN，适用于地质和土壤分析'
        }
    }
