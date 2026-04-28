import os
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.model.predict import ModelPredictor
from src.utils.postprocessing import PostProcessor
from src.data.preprocessing import calculate_building_area, calculate_building_count


class BatchProcessor:
    def __init__(
        self,
        predictor: ModelPredictor,
        post_processor: PostProcessor
    ):
        self.predictor = predictor
        self.post_processor = post_processor
    
    def process_single(
        self,
        image_path: str,
        threshold: float = 0.5,
        apply_morphology: bool = True,
        kernel_size: int = 3,
        min_object_size: int = 100
    ) -> Dict[str, Any]:
        try:
            binary_mask, raw_prediction, original_image = self.predictor.predict_from_file(
                image_path, threshold=threshold, return_raw=True
            )
            
            if apply_morphology:
                binary_mask = self.post_processor.apply_full_pipeline(
                    binary_mask,
                    kernel_size=kernel_size,
                    min_object_size=min_object_size
                )
            
            overlay = self.predictor.preprocessor.overlay_mask(original_image, binary_mask)
            
            area = calculate_building_area(binary_mask)
            building_count = calculate_building_count(binary_mask)
            
            return {
                'success': True,
                'image_path': image_path,
                'binary_mask': binary_mask,
                'raw_prediction': raw_prediction,
                'original_image': original_image,
                'overlay': overlay,
                'building_area': area,
                'building_count': building_count
            }
        
        except Exception as e:
            return {
                'success': False,
                'image_path': image_path,
                'error': str(e)
            }
    
    def process_batch(
        self,
        image_paths: List[str],
        threshold: float = 0.5,
        apply_morphology: bool = True,
        kernel_size: int = 3,
        min_object_size: int = 100,
        max_workers: int = 4
    ) -> List[Dict[str, Any]]:
        results = []
        total = len(image_paths)
        
        print(f"开始批量处理 {total} 张图像...")
        
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self.process_single,
                        path,
                        threshold,
                        apply_morphology,
                        kernel_size,
                        min_object_size
                    ): path for path in image_paths
                }
                
                for i, future in enumerate(as_completed(futures)):
                    result = future.result()
                    results.append(result)
                    
                    if (i + 1) % 10 == 0 or (i + 1) == total:
                        print(f"  已处理: {i + 1}/{total}")
        else:
            for i, path in enumerate(image_paths):
                result = self.process_single(
                    path,
                    threshold,
                    apply_morphology,
                    kernel_size,
                    min_object_size
                )
                results.append(result)
                
                if (i + 1) % 10 == 0 or (i + 1) == total:
                    print(f"  已处理: {i + 1}/{total}")
        
        successful = sum(1 for r in results if r.get('success', False))
        failed = total - successful
        
        print(f"批量处理完成: 成功 {successful}, 失败 {failed}")
        
        return results
    
    def process_directory(
        self,
        directory: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.tif', '.tiff'),
        threshold: float = 0.5,
        apply_morphology: bool = True,
        kernel_size: int = 3,
        min_object_size: int = 100,
        max_workers: int = 4
    ) -> List[Dict[str, Any]]:
        image_paths = []
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(extensions):
                    image_paths.append(os.path.join(root, file))
        
        if not image_paths:
            print(f"警告: 目录 {directory} 中没有找到支持的图像文件")
            return []
        
        print(f"在目录中找到 {len(image_paths)} 张图像")
        
        return self.process_batch(
            image_paths,
            threshold,
            apply_morphology,
            kernel_size,
            min_object_size,
            max_workers
        )
    
    def get_statistics(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        successful_results = [r for r in results if r.get('success', False)]
        failed_results = [r for r in results if not r.get('success', False)]
        
        if not successful_results:
            return {
                'total': len(results),
                'successful': 0,
                'failed': len(results),
                'error': '没有成功处理的图像'
            }
        
        areas = [r['building_area'] for r in successful_results]
        counts = [r['building_count'] for r in successful_results]
        
        return {
            'total': len(results),
            'successful': len(successful_results),
            'failed': len(failed_results),
            'statistics': {
                'total_buildings': sum(counts),
                'total_area': sum(areas),
                'min_area': min(areas),
                'max_area': max(areas),
                'mean_area': np.mean(areas),
                'std_area': np.std(areas),
                'min_buildings': min(counts),
                'max_buildings': max(counts),
                'mean_buildings': np.mean(counts),
                'std_buildings': np.std(counts)
            },
            'failed_images': [
                {
                    'image_path': r['image_path'],
                    'error': r.get('error', 'Unknown error')
                }
                for r in failed_results
            ]
        }
