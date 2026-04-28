import os
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

import tensorflow as tf

from config import Config
from src.model.unet import build_unet, build_unet_plus_plus
from src.model.predict import ModelPredictor
from src.data.multispectral import MultispectralImageProcessor


class ModelManager:
    def __init__(self):
        self.current_model: Optional[tf.keras.Model] = None
        self.current_model_name: Optional[str] = None
        self.current_model_type: Optional[str] = None
        self.predictor: Optional[ModelPredictor] = None
        self.multispectral_processor = MultispectralImageProcessor(
            image_size=Config.IMAGE_SIZE,
            max_bands=Config.MAX_BANDS
        )
        self.available_models: Dict[str, Dict[str, Any]] = {}
        
        self._scan_available_models()
    
    def _scan_available_models(self) -> Dict[str, Dict[str, Any]]:
        self.available_models = Config.get_available_models()
        return self.available_models
    
    def _get_custom_objects(self) -> Dict[str, Any]:
        from src.model.losses import LossFunctions
        from src.model.metrics import Metrics
        from src.model.unet_pp_losses import UNetPlusPlusLosses, create_deep_supervision_loss
        
        custom_objects = {
            'dice_loss': LossFunctions.dice_loss,
            'bce_dice_loss': LossFunctions.bce_dice_loss,
            'focal_loss': LossFunctions.focal_loss,
            'tversky_loss': LossFunctions.tversky_loss,
            'combo_loss': LossFunctions.combo_loss,
            'iou': Metrics.iou,
            'dice_coef': Metrics.dice_coef,
            'precision': Metrics.precision,
            'recall': Metrics.recall,
            'f1_score': Metrics.f1_score,
            'accuracy': Metrics.accuracy,
            'specificity': Metrics.specificity,
        }
        
        return custom_objects
    
    def list_available_models(self) -> Dict[str, Dict[str, Any]]:
        self._scan_available_models()
        return self.available_models
    
    def load_model(
        self,
        model_name: Optional[str] = None,
        model_path: Optional[str] = None,
        model_type: Optional[str] = None
    ) -> Tuple[bool, str]:
        if model_name and model_name in self.available_models:
            model_config = self.available_models[model_name]
            model_path = model_config['path']
            model_type = model_config.get('type', 'unet')
        elif model_path and os.path.exists(model_path):
            model_name = os.path.basename(model_path)
            if model_type is None:
                model_type = 'unet++' if 'unet++' in model_name.lower() or 'unet_plus' in model_name.lower() else 'unet'
        else:
            model_files = [f for f in os.listdir(Config.SAVED_MODELS_DIR) if f.endswith('.h5')]
            if model_files:
                model_name = sorted(model_files)[-1]
                model_path = os.path.join(Config.SAVED_MODELS_DIR, model_name)
                model_type = 'unet++' if 'unet++' in model_name.lower() or 'unet_plus' in model_name.lower() else 'unet'
            else:
                return False, "没有找到可用的模型文件"
        
        try:
            custom_objects = self._get_custom_objects()
            
            self.current_model = tf.keras.models.load_model(
                model_path,
                custom_objects=custom_objects,
                compile=False
            )
            
            self.current_model_name = model_name
            self.current_model_type = model_type
            
            self.predictor = ModelPredictor(model_path=None)
            self.predictor.model = self.current_model
            self.predictor.model_path = model_path
            
            if model_name not in self.available_models:
                Config.register_model(model_name, model_path, model_type)
            
            return True, f"模型 {model_name} 加载成功"
        
        except Exception as e:
            return False, f"加载模型失败: {str(e)}"
    
    def get_current_model_info(self) -> Optional[Dict[str, Any]]:
        if self.current_model is None:
            return None
        
        return {
            'name': self.current_model_name,
            'type': self.current_model_type,
            'input_shape': self.current_model.input_shape,
            'output_shape': self.current_model.output_shape,
            'layers_count': len(self.current_model.layers)
        }
    
    def predict(
        self,
        image: np.ndarray,
        threshold: float = 0.5,
        spatial_resolution: float = Config.SPATIAL_RESOLUTION,
        apply_postprocessing: bool = True,
        postprocessing_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.predictor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        post_config = postprocessing_config or Config.POSTPROCESSING
        
        binary_mask, raw_prediction = self.predictor.predict(
            image, threshold=threshold, return_raw=True
        )
        
        if apply_postprocessing:
            from src.utils.postprocessing import PostProcessor
            post_processor = PostProcessor()
            
            if post_config.get('apply_morphology', True):
                binary_mask = post_processor.apply_full_pipeline(
                    binary_mask,
                    kernel_size=post_config.get('kernel_size', 3),
                    min_object_size=post_config.get('min_object_size', 100),
                    fill_holes=post_config.get('fill_holes', True)
                )
        
        from src.data.preprocessing import calculate_building_area, calculate_building_count
        
        building_area = calculate_building_area(binary_mask, spatial_resolution)
        building_count = calculate_building_count(binary_mask)
        
        overlay = self.predictor.preprocessor.overlay_mask(image, binary_mask)
        
        return {
            'binary_mask': binary_mask,
            'raw_prediction': raw_prediction,
            'overlay': overlay,
            'building_area': building_area,
            'building_count': building_count,
            'spatial_resolution': spatial_resolution
        }
    
    def predict_from_file(
        self,
        filepath: str,
        threshold: float = 0.5,
        spatial_resolution: float = Config.SPATIAL_RESOLUTION,
        apply_postprocessing: bool = True,
        selected_bands: Optional[List[int]] = None,
        is_multispectral: bool = False
    ) -> Dict[str, Any]:
        if is_multispectral or filepath.lower().endswith(('.tif', '.tiff')):
            try:
                image, metadata = self.multispectral_processor.read_multispectral_tif(
                    filepath, selected_bands=selected_bands
                )
                
                num_bands = metadata.get('num_bands', 3)
                if num_bands >= 3:
                    rgb_image = self.multispectral_processor.create_rgb_composite(image)
                else:
                    rgb_image = image[..., 0] if len(image.shape) == 3 else image
                    if len(rgb_image.shape) == 2:
                        rgb_image = np.stack([rgb_image, rgb_image, rgb_image], axis=-1)
                
                preprocessed, _ = self.multispectral_processor.preprocess_multispectral(
                    image, target_size=Config.IMAGE_SIZE
                )
                
                if preprocessed.shape[2] != self.current_model.input_shape[-1]:
                    if preprocessed.shape[2] > self.current_model.input_shape[-1]:
                        preprocessed = preprocessed[..., :self.current_model.input_shape[-1]]
                    else:
                        pad_width = self.current_model.input_shape[-1] - preprocessed.shape[2]
                        preprocessed = np.pad(
                            preprocessed,
                            ((0, 0), (0, 0), (0, pad_width)),
                            mode='constant'
                        )
                
                preprocessed = np.expand_dims(preprocessed, axis=0)
                
                prediction = self.current_model.predict(preprocessed, verbose=0)
                
                if isinstance(prediction, list):
                    prediction = prediction[-1]
                
                binary_mask = self.predictor.preprocessor.postprocess_prediction(
                    prediction, rgb_image.shape[:2], threshold
                )
                
            except Exception as e:
                print(f"多光谱处理失败，使用普通方式读取: {e}")
                rgb_image = self.predictor.preprocessor.read_image(filepath)
                return self.predict(
                    rgb_image, threshold, spatial_resolution, apply_postprocessing
                )
        else:
            rgb_image = self.predictor.preprocessor.read_image(filepath)
            return self.predict(
                rgb_image, threshold, spatial_resolution, apply_postprocessing
            )
        
        if apply_postprocessing:
            from src.utils.postprocessing import PostProcessor
            post_processor = PostProcessor()
            post_config = Config.POSTPROCESSING
            
            if post_config.get('apply_morphology', True):
                binary_mask = post_processor.apply_full_pipeline(
                    binary_mask,
                    kernel_size=post_config.get('kernel_size', 3),
                    min_object_size=post_config.get('min_object_size', 100),
                    fill_holes=post_config.get('fill_holes', True)
                )
        
        from src.data.preprocessing import calculate_building_area, calculate_building_count
        
        building_area = calculate_building_area(binary_mask, spatial_resolution)
        building_count = calculate_building_count(binary_mask)
        
        overlay = self.predictor.preprocessor.overlay_mask(rgb_image, binary_mask)
        
        return {
            'binary_mask': binary_mask,
            'raw_prediction': None,
            'overlay': overlay,
            'original_image': rgb_image,
            'building_area': building_area,
            'building_count': building_count,
            'spatial_resolution': spatial_resolution,
            'metadata': metadata if 'metadata' in locals() else None
        }
    
    def switch_model(self, model_name: str) -> Tuple[bool, str]:
        return self.load_model(model_name=model_name)
    
    def unload_model(self):
        self.current_model = None
        self.current_model_name = None
        self.current_model_type = None
        self.predictor = None


_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
