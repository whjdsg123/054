import os
import sys
import numpy as np
from typing import Optional, Tuple, Dict, Any

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config
from src.data.preprocessing import ImagePreprocessor, calculate_building_area, calculate_building_count
from src.model.metrics import calculate_metrics


class ModelPredictor:
    def __init__(
        self,
        model_path: Optional[str] = None,
        image_size: Tuple[int, int] = Config.IMAGE_SIZE,
        input_channels: int = Config.INPUT_CHANNELS
    ):
        self.model_path = model_path
        self.image_size = image_size
        self.input_channels = input_channels
        self.model = None
        self.preprocessor = ImagePreprocessor(image_size=image_size, input_channels=input_channels)
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        from src.model.losses import LossFunctions
        from src.model.metrics import Metrics
        
        custom_objects = {
            'dice_loss': LossFunctions.dice_loss,
            'bce_dice_loss': LossFunctions.bce_dice_loss,
            'focal_loss': LossFunctions.focal_loss,
            'tversky_loss': LossFunctions.tversky_loss,
            'iou': Metrics.iou,
            'dice_coef': Metrics.dice_coef,
            'precision': Metrics.precision,
            'recall': Metrics.recall,
            'f1_score': Metrics.f1_score,
            'accuracy': Metrics.accuracy,
            'specificity': Metrics.specificity
        }
        
        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects
        )
        self.model_path = model_path
        print(f"模型已加载: {model_path}")
    
    def predict(
        self,
        image: np.ndarray,
        threshold: float = 0.5,
        return_raw: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.model is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        preprocessed_image, original_shape = self.preprocessor.preprocess_for_prediction(image)
        
        prediction = self.model.predict(preprocessed_image, verbose=0)
        
        if isinstance(prediction, list):
            prediction = prediction[-1]
        
        binary_mask = self.preprocessor.postprocess_prediction(
            prediction, original_shape, threshold
        )
        
        if return_raw:
            raw_prediction = tf.image.resize(
                prediction[0], original_shape, method='bilinear'
            ).numpy()
            if len(raw_prediction.shape) == 3 and raw_prediction.shape[2] == 1:
                raw_prediction = raw_prediction[..., 0]
            return binary_mask, raw_prediction
        
        return binary_mask, None
    
    def predict_from_file(
        self,
        image_path: str,
        threshold: float = 0.5,
        return_raw: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        image = self.preprocessor.read_image(image_path)
        binary_mask, raw_prediction = self.predict(image, threshold, return_raw)
        return binary_mask, raw_prediction, image
    
    def predict_batch(
        self,
        image_paths: list,
        threshold: float = 0.5,
        save_masks: bool = False,
        output_dir: Optional[str] = None
    ) -> list:
        results = []
        
        for image_path in image_paths:
            try:
                binary_mask, raw_prediction, original_image = self.predict_from_file(
                    image_path, threshold, return_raw=True
                )
                
                area = calculate_building_area(binary_mask, Config.SPATIAL_RESOLUTION)
                building_count = calculate_building_count(binary_mask)
                
                result = {
                    'image_path': image_path,
                    'binary_mask': binary_mask,
                    'raw_prediction': raw_prediction,
                    'original_image': original_image,
                    'building_area': area,
                    'building_count': building_count
                }
                
                if save_masks and output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    base_name = os.path.splitext(os.path.basename(image_path))[0]
                    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
                    self.preprocessor.save_image(mask_path, binary_mask)
                    result['mask_path'] = mask_path
                    
                    overlay = self.preprocessor.overlay_mask(original_image, binary_mask)
                    overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
                    self.preprocessor.save_image(overlay_path, overlay)
                    result['overlay_path'] = overlay_path
                
                results.append(result)
                
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def evaluate_with_ground_truth(
        self,
        image_path: str,
        mask_path: str,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        binary_mask, raw_prediction, original_image = self.predict_from_file(
            image_path, threshold, return_raw=True
        )
        
        ground_truth = self.preprocessor.read_image(mask_path)
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth[..., 0]
        
        ground_truth_binary = (ground_truth > 127).astype(np.uint8) * 255
        
        if ground_truth_binary.shape != binary_mask.shape:
            ground_truth_binary = self.preprocessor.resize(
                ground_truth_binary, binary_mask.shape[:2], interpolation='nearest'
            )
        
        metrics = calculate_metrics(
            ground_truth_binary.astype(np.float32) / 255.0,
            binary_mask.astype(np.float32) / 255.0,
            threshold
        )
        
        area = calculate_building_area(binary_mask, Config.SPATIAL_RESOLUTION)
        building_count = calculate_building_count(binary_mask)
        
        return {
            'metrics': metrics,
            'prediction': binary_mask,
            'ground_truth': ground_truth_binary,
            'original_image': original_image,
            'building_area': area,
            'building_count': building_count
        }


def predict_image(
    image_path: str,
    model_path: Optional[str] = None,
    threshold: float = 0.5,
    output_dir: Optional[str] = None
):
    if model_path is None:
        model_files = [f for f in os.listdir(Config.SAVED_MODELS_DIR) if f.endswith('.h5')]
        if not model_files:
            raise ValueError("未找到保存的模型，请先训练模型或指定模型路径")
        model_path = os.path.join(Config.SAVED_MODELS_DIR, sorted(model_files)[-1])
    
    predictor = ModelPredictor(model_path=model_path)
    
    binary_mask, raw_prediction, original_image = predictor.predict_from_file(
        image_path, threshold, return_raw=True
    )
    
    area = calculate_building_area(binary_mask, Config.SPATIAL_RESOLUTION)
    building_count = calculate_building_count(binary_mask)
    
    print(f"建筑物数量: {building_count}")
    print(f"建筑物占地面积: {area:.2f} 平方米")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
        predictor.preprocessor.save_image(mask_path, binary_mask)
        print(f"掩膜已保存: {mask_path}")
        
        overlay = predictor.preprocessor.overlay_mask(original_image, binary_mask)
        overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
        predictor.preprocessor.save_image(overlay_path, overlay)
        print(f"叠加图已保存: {overlay_path}")
    
    return {
        'binary_mask': binary_mask,
        'raw_prediction': raw_prediction,
        'original_image': original_image,
        'building_area': area,
        'building_count': building_count
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='图像预测')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--model', type=str, help='模型路径')
    parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值')
    parser.add_argument('--output', type=str, help='输出目录')
    
    args = parser.parse_args()
    
    predict_image(
        image_path=args.image,
        model_path=args.model,
        threshold=args.threshold,
        output_dir=args.output
    )
