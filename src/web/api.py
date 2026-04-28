import os
import sys
import uuid
import json
import base64
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any
from werkzeug.utils import secure_filename

from flask import Blueprint, request, jsonify, current_app

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config
from src.model.model_manager import get_model_manager, ModelManager
from src.model.predict import ModelPredictor
from src.data.preprocessing import calculate_building_area, calculate_building_count
from src.data.multispectral import MultispectralImageProcessor, is_multispectral_file
from src.utils.postprocessing import PostProcessor
from src.utils.geojson_generator import GeoJSONGenerator
from src.utils.evaluation import Evaluator
from src.utils.batch_processor import BatchProcessor
from src.utils.report_generator import ReportGenerator

api_bp = Blueprint('api', __name__)

model_manager: Optional[ModelManager] = None
post_processor = PostProcessor()
geojson_generator = GeoJSONGenerator()
evaluator = Evaluator()
multispectral_processor = MultispectralImageProcessor(
    image_size=Config.IMAGE_SIZE,
    max_bands=Config.MAX_BANDS
)


def get_manager() -> ModelManager:
    global model_manager
    if model_manager is None:
        model_manager = get_model_manager()
        
        if model_manager.current_model is None:
            success, message = model_manager.load_model()
            if not success:
                print(f"警告: {message}")
    
    return model_manager


def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def encode_image_to_base64(image: np.ndarray) -> str:
    import cv2
    _, buffer = cv2.imencode('.png', image)
    return base64.b64encode(buffer).decode('utf-8')


@api_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })


@api_bp.route('/models', methods=['GET'])
def list_models():
    try:
        manager = get_manager()
        available_models = manager.list_available_models()
        current_model = manager.get_current_model_info()
        
        return jsonify({
            'success': True,
            'available_models': [
                {
                    'name': name,
                    'path': config['path'],
                    'type': config.get('type', 'unet')
                }
                for name, config in available_models.items()
            ],
            'current_model': current_model
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/models/switch', methods=['POST'])
def switch_model():
    try:
        data = request.get_json() or request.form
        model_name = data.get('model_name')
        
        if not model_name:
            return jsonify({'error': '需要指定模型名称'}), 400
        
        manager = get_manager()
        success, message = manager.switch_model(model_name)
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'current_model': manager.get_current_model_info()
            })
        else:
            return jsonify({'error': message}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/models/current', methods=['GET'])
def get_current_model():
    try:
        manager = get_manager()
        current_model = manager.get_current_model_info()
        
        return jsonify({
            'success': True,
            'current_model': current_model
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'error': '没有上传图像文件'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': f'不支持的文件格式，支持的格式: {Config.ALLOWED_EXTENSIONS}'}), 400
        
        filename = secure_filename(file.filename)
        unique_id = str(uuid.uuid4())
        save_filename = f"{unique_id}_{filename}"
        upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], save_filename)
        file.save(upload_path)
        
        threshold = float(request.form.get('threshold', 0.5))
        apply_morphology = request.form.get('apply_morphology', 'true').lower() == 'true'
        kernel_size = int(request.form.get('kernel_size', 3))
        spatial_resolution = float(request.form.get('spatial_resolution', Config.SPATIAL_RESOLUTION))
        
        is_multispectral = request.form.get('is_multispectral', 'false').lower() == 'true'
        selected_bands_str = request.form.get('selected_bands', None)
        selected_bands = None
        if selected_bands_str:
            try:
                selected_bands = [int(b.strip()) for b in selected_bands_str.split(',')]
            except ValueError:
                selected_bands = None
        
        manager = get_manager()
        
        result = manager.predict_from_file(
            upload_path,
            threshold=threshold,
            spatial_resolution=spatial_resolution,
            apply_postprocessing=apply_morphology,
            selected_bands=selected_bands,
            is_multispectral=is_multispectral
        )
        
        binary_mask = result['binary_mask']
        overlay = result['overlay']
        original_image = result.get('original_image')
        
        if original_image is None:
            original_image = manager.predictor.preprocessor.read_image(upload_path)
        
        area = result['building_area']
        building_count = result['building_count']
        
        result_id = unique_id
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], result_id)
        os.makedirs(result_dir, exist_ok=True)
        
        original_path = os.path.join(result_dir, 'original.png')
        mask_path = os.path.join(result_dir, 'mask.png')
        overlay_path = os.path.join(result_dir, 'overlay.png')
        geojson_path = os.path.join(result_dir, 'buildings.geojson')
        
        manager.predictor.preprocessor.save_image(original_path, original_image)
        manager.predictor.preprocessor.save_image(mask_path, binary_mask)
        manager.predictor.preprocessor.save_image(overlay_path, overlay)
        
        contours = post_processor.extract_contours(binary_mask)
        geojson_data = geojson_generator.contours_to_geojson(
            contours, 
            original_image.shape[:2],
            pixel_resolution=spatial_resolution
        )
        geojson_generator.save_geojson(geojson_data, geojson_path)
        
        result = {
            'success': True,
            'result_id': result_id,
            'original_filename': filename,
            'statistics': {
                'building_count': building_count,
                'total_area': area,
                'area_unit': 'square meters'
            },
            'images': {
                'original': f'/api/result-image/{result_id}/original',
                'mask': f'/api/result-image/{result_id}/mask',
                'overlay': f'/api/result-image/{result_id}/overlay'
            },
            'downloads': {
                'mask': f'/api/download/{result_id}/mask',
                'geojson': f'/api/download/{result_id}/geojson'
            },
            'processing_info': {
                'threshold': threshold,
                'apply_morphology': apply_morphology,
                'kernel_size': kernel_size,
                'spatial_resolution': spatial_resolution,
                'is_multispectral': is_multispectral
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/result-image/<result_id>/<image_type>', methods=['GET'])
def get_result_image(result_id, image_type):
    result_dir = os.path.join(current_app.config['RESULT_FOLDER'], result_id)
    
    image_files = {
        'original': 'original.png',
        'mask': 'mask.png',
        'overlay': 'overlay.png',
        'prediction': 'prediction.png',
        'ground_truth': 'ground_truth.png'
    }
    
    if image_type not in image_files:
        return jsonify({'error': '无效的图像类型'}), 400
    
    image_path = os.path.join(result_dir, image_files[image_type])
    
    if not os.path.exists(image_path):
        return jsonify({'error': '图像不存在'}), 404
    
    from flask import send_file
    return send_file(image_path, mimetype='image/png')


@api_bp.route('/download/<result_id>/<file_type>', methods=['GET'])
def download_result(result_id, file_type):
    result_dir = os.path.join(current_app.config['RESULT_FOLDER'], result_id)
    
    files = {
        'mask': ('mask.png', 'image/png'),
        'geojson': ('buildings.geojson', 'application/geo+json')
    }
    
    if file_type not in files:
        return jsonify({'error': '无效的文件类型'}), 400
    
    filename, mimetype = files[file_type]
    file_path = os.path.join(result_dir, filename)
    
    if not os.path.exists(file_path):
        return jsonify({'error': '文件不存在'}), 404
    
    from flask import send_file
    return send_file(file_path, mimetype=mimetype, as_attachment=True)


@api_bp.route('/evaluate', methods=['POST'])
def evaluate():
    try:
        if 'image' not in request.files or 'mask' not in request.files:
            return jsonify({'error': '需要同时上传图像和真值掩膜'}), 400
        
        image_file = request.files['image']
        mask_file = request.files['mask']
        
        if image_file.filename == '' or mask_file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        unique_id = str(uuid.uuid4())
        
        image_filename = secure_filename(image_file.filename)
        mask_filename = secure_filename(mask_file.filename)
        
        image_path = os.path.join(current_app.config['UPLOAD_FOLDER'], f"{unique_id}_image_{image_filename}")
        mask_path = os.path.join(current_app.config['UPLOAD_FOLDER'], f"{unique_id}_mask_{mask_filename}")
        
        image_file.save(image_path)
        mask_file.save(mask_path)
        
        threshold = float(request.form.get('threshold', 0.5))
        spatial_resolution = float(request.form.get('spatial_resolution', Config.SPATIAL_RESOLUTION))
        
        manager = get_manager()
        
        predict_result = manager.predict_from_file(
            image_path,
            threshold=threshold,
            spatial_resolution=spatial_resolution,
            apply_postprocessing=True
        )
        
        prediction = predict_result['binary_mask']
        original_image = predict_result.get('original_image')
        if original_image is None:
            original_image = manager.predictor.preprocessor.read_image(image_path)
        
        ground_truth = manager.predictor.preprocessor.read_image(mask_path)
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth[..., 0]
        
        ground_truth_binary = (ground_truth > 127).astype(np.uint8) * 255
        
        if ground_truth_binary.shape != prediction.shape:
            ground_truth_binary = manager.predictor.preprocessor.resize(
                ground_truth_binary, prediction.shape[:2], interpolation='nearest'
            )
        
        metrics = evaluator.evaluate_single(
            prediction.astype(np.float32) / 255.0,
            ground_truth_binary.astype(np.float32) / 255.0,
            threshold
        )
        
        overlay = manager.predictor.preprocessor.overlay_mask(original_image, prediction)
        
        diff_image = create_difference_image(prediction, ground_truth_binary)
        
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], unique_id)
        os.makedirs(result_dir, exist_ok=True)
        
        manager.predictor.preprocessor.save_image(os.path.join(result_dir, 'overlay.png'), overlay)
        manager.predictor.preprocessor.save_image(os.path.join(result_dir, 'prediction.png'), prediction)
        manager.predictor.preprocessor.save_image(os.path.join(result_dir, 'ground_truth.png'), ground_truth_binary)
        manager.predictor.preprocessor.save_image(os.path.join(result_dir, 'diff.png'), diff_image)
        manager.predictor.preprocessor.save_image(os.path.join(result_dir, 'original.png'), original_image)
        
        return jsonify({
            'success': True,
            'result_id': unique_id,
            'metrics': metrics,
            'statistics': {
                'building_count': predict_result['building_count'],
                'total_area': predict_result['building_area']
            },
            'images': {
                'original': f'/api/result-image/{unique_id}/original',
                'overlay': f'/api/result-image/{unique_id}/overlay',
                'prediction': f'/api/result-image/{unique_id}/prediction',
                'ground_truth': f'/api/result-image/{unique_id}/ground_truth',
                'diff': f'/api/result-image/{unique_id}/diff'
            }
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def create_difference_image(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    if len(prediction.shape) == 3:
        pred_binary = (prediction[..., 0] > 127).astype(np.uint8)
    else:
        pred_binary = (prediction > 127).astype(np.uint8)
    
    if len(ground_truth.shape) == 3:
        gt_binary = (ground_truth[..., 0] > 127).astype(np.uint8)
    else:
        gt_binary = (ground_truth > 127).astype(np.uint8)
    
    diff_image = np.zeros((*pred_binary.shape, 3), dtype=np.uint8)
    
    true_positive = (pred_binary == 1) & (gt_binary == 1)
    false_positive = (pred_binary == 1) & (gt_binary == 0)
    false_negative = (pred_binary == 0) & (gt_binary == 1)
    true_negative = (pred_binary == 0) & (gt_binary == 0)
    
    diff_image[true_positive] = [255, 255, 255]
    diff_image[false_positive] = [255, 0, 0]
    diff_image[false_negative] = [0, 0, 255]
    diff_image[true_negative] = [0, 0, 0]
    
    return diff_image


@api_bp.route('/batch/predict', methods=['POST'])
def batch_predict():
    try:
        if 'images' not in request.files:
            return jsonify({'error': '没有上传图像文件'}), 400
        
        files = request.files.getlist('images')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': '没有选择文件'}), 400
        
        batch_id = str(uuid.uuid4())
        batch_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], batch_id)
        os.makedirs(batch_dir, exist_ok=True)
        
        threshold = float(request.form.get('threshold', 0.5))
        apply_morphology = request.form.get('apply_morphology', 'true').lower() == 'true'
        kernel_size = int(request.form.get('kernel_size', 3))
        spatial_resolution = float(request.form.get('spatial_resolution', Config.SPATIAL_RESOLUTION))
        
        has_ground_truth = 'masks' in request.files
        ground_truth_files = {}
        
        if has_ground_truth:
            mask_files = request.files.getlist('masks')
            for mf in mask_files:
                if mf.filename:
                    base_name = os.path.splitext(os.path.basename(mf.filename))[0]
                    ground_truth_files[base_name] = mf
        
        image_paths = []
        image_masks = {}
        
        for file in files:
            if file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                base_name = os.path.splitext(filename)[0]
                save_path = os.path.join(batch_dir, filename)
                file.save(save_path)
                image_paths.append(save_path)
                
                if base_name in ground_truth_files:
                    mask_file = ground_truth_files[base_name]
                    mask_path = os.path.join(batch_dir, f"{base_name}_mask.png")
                    mask_file.save(mask_path)
                    image_masks[save_path] = mask_path
        
        if not image_paths:
            return jsonify({'error': '没有有效的图像文件'}), 400
        
        manager = get_manager()
        
        results = []
        all_metrics = []
        
        for image_path in image_paths:
            try:
                result = manager.predict_from_file(
                    image_path,
                    threshold=threshold,
                    spatial_resolution=spatial_resolution,
                    apply_postprocessing=apply_morphology
                )
                
                result_dict = {
                    'success': True,
                    'image_path': image_path,
                    'binary_mask': result['binary_mask'],
                    'overlay': result['overlay'],
                    'original_image': result.get('original_image'),
                    'building_area': result['building_area'],
                    'building_count': result['building_count']
                }
                
                if image_path in image_masks:
                    mask_path = image_masks[image_path]
                    ground_truth = manager.predictor.preprocessor.read_image(mask_path)
                    if len(ground_truth.shape) == 3:
                        ground_truth = ground_truth[..., 0]
                    
                    ground_truth_binary = (ground_truth > 127).astype(np.uint8) * 255
                    prediction = result['binary_mask']
                    
                    if ground_truth_binary.shape != prediction.shape:
                        ground_truth_binary = manager.predictor.preprocessor.resize(
                            ground_truth_binary, prediction.shape[:2], interpolation='nearest'
                        )
                    
                    metrics = evaluator.evaluate_single(
                        prediction.astype(np.float32) / 255.0,
                        ground_truth_binary.astype(np.float32) / 255.0,
                        threshold
                    )
                    
                    result_dict['metrics'] = metrics
                    all_metrics.append(metrics)
                
                results.append(result_dict)
                
            except Exception as e:
                results.append({
                    'success': False,
                    'image_path': image_path,
                    'error': str(e)
                })
        
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], batch_id)
        os.makedirs(result_dir, exist_ok=True)
        
        saved_results = []
        all_areas = []
        all_counts = []
        
        for result in results:
            if not result.get('success', False):
                saved_results.append({
                    'filename': result['image_path'],
                    'error': result.get('error', '处理失败')
                })
                continue
            
            base_name = os.path.splitext(os.path.basename(result['image_path']))[0]
            image_result_dir = os.path.join(result_dir, base_name)
            os.makedirs(image_result_dir, exist_ok=True)
            
            manager.predictor.preprocessor.save_image(
                os.path.join(image_result_dir, 'mask.png'),
                result['binary_mask']
            )
            manager.predictor.preprocessor.save_image(
                os.path.join(image_result_dir, 'overlay.png'),
                result['overlay']
            )
            
            contours = post_processor.extract_contours(result['binary_mask'])
            geojson_data = geojson_generator.contours_to_geojson(
                contours, 
                result['original_image'].shape[:2] if result.get('original_image') is not None else Config.IMAGE_SIZE,
                pixel_resolution=spatial_resolution
            )
            geojson_generator.save_geojson(
                geojson_data,
                os.path.join(image_result_dir, 'buildings.geojson')
            )
            
            result_entry = {
                'filename': base_name,
                'building_count': result['building_count'],
                'total_area': result['building_area'],
                'images': {
                    'mask': f'/api/batch-result/{batch_id}/{base_name}/mask',
                    'overlay': f'/api/batch-result/{batch_id}/{base_name}/overlay'
                },
                'downloads': {
                    'mask': f'/api/batch-download/{batch_id}/{base_name}/mask',
                    'geojson': f'/api/batch-download/{batch_id}/{base_name}/geojson'
                }
            }
            
            if 'metrics' in result:
                result_entry['metrics'] = result['metrics']
            
            saved_results.append(result_entry)
            
            all_areas.append(result['building_area'])
            all_counts.append(result['building_count'])
        
        statistics = {
            'total_images': len(saved_results),
            'total_buildings': sum(all_counts) if all_counts else 0,
            'total_area': sum(all_areas) if all_areas else 0.0,
            'avg_buildings_per_image': float(np.mean(all_counts)) if all_counts else 0.0,
            'avg_area_per_image': float(np.mean(all_areas)) if all_areas else 0.0
        }
        
        if all_metrics:
            metric_keys = ['iou', 'dice', 'precision', 'recall', 'f1_score', 'accuracy', 'specificity']
            aggregated_metrics = {}
            for key in metric_keys:
                values = [m[key] for m in all_metrics if key in m]
                if values:
                    aggregated_metrics[f'mean_{key}'] = float(np.mean(values))
                    aggregated_metrics[f'std_{key}'] = float(np.std(values))
            
            statistics['metrics_summary'] = aggregated_metrics
        
        report_generator = ReportGenerator()
        
        report_data = saved_results.copy()
        for i, r in enumerate(report_data):
            if 'metrics' in r and i < len(results):
                r['building_count'] = results[i].get('building_count', 0)
                r['total_area'] = results[i].get('building_area', 0.0)
        
        report_path = report_generator.generate_report(
            report_data,
            statistics,
            os.path.join(result_dir, 'report.pdf')
        )
        
        return jsonify({
            'success': True,
            'batch_id': batch_id,
            'statistics': statistics,
            'results': saved_results,
            'report': f'/api/batch-download/{batch_id}/report'
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/batch-result/<batch_id>/<image_name>/<image_type>', methods=['GET'])
def get_batch_result_image(batch_id, image_name, image_type):
    result_dir = os.path.join(current_app.config['RESULT_FOLDER'], batch_id, image_name)
    
    image_files = {
        'mask': 'mask.png',
        'overlay': 'overlay.png'
    }
    
    if image_type not in image_files:
        return jsonify({'error': '无效的图像类型'}), 400
    
    image_path = os.path.join(result_dir, image_files[image_type])
    
    if not os.path.exists(image_path):
        return jsonify({'error': '图像不存在'}), 404
    
    from flask import send_file
    return send_file(image_path, mimetype='image/png')


@api_bp.route('/batch-download/<batch_id>/<image_name>/<file_type>', methods=['GET'])
def download_batch_result(batch_id, image_name, file_type):
    if image_name == 'report':
        report_path = os.path.join(current_app.config['RESULT_FOLDER'], batch_id, 'report.pdf')
        if not os.path.exists(report_path):
            report_path = report_path.replace('.pdf', '.txt')
        
        if os.path.exists(report_path):
            from flask import send_file
            if report_path.endswith('.pdf'):
                return send_file(report_path, mimetype='application/pdf', as_attachment=True)
            else:
                return send_file(report_path, mimetype='text/plain', as_attachment=True)
        else:
            return jsonify({'error': '报告不存在'}), 404
    
    result_dir = os.path.join(current_app.config['RESULT_FOLDER'], batch_id, image_name)
    
    files = {
        'mask': ('mask.png', 'image/png'),
        'geojson': ('buildings.geojson', 'application/geo+json')
    }
    
    if file_type not in files:
        return jsonify({'error': '无效的文件类型'}), 400
    
    filename, mimetype = files[file_type]
    file_path = os.path.join(result_dir, filename)
    
    if not os.path.exists(file_path):
        return jsonify({'error': '文件不存在'}), 404
    
    from flask import send_file
    return send_file(file_path, mimetype=mimetype, as_attachment=True)


@api_bp.route('/model/info', methods=['GET'])
def get_model_info():
    try:
        manager = get_manager()
        available_models = manager.list_available_models()
        current_model = manager.get_current_model_info()
        
        return jsonify({
            'success': True,
            'models_available': len(available_models),
            'models': [
                {
                    'name': name,
                    'path': config['path'],
                    'type': config.get('type', 'unet')
                }
                for name, config in available_models.items()
            ],
            'current_model': current_model,
            'config': {
                'image_size': Config.IMAGE_SIZE,
                'input_channels': Config.INPUT_CHANNELS,
                'num_classes': Config.NUM_CLASSES,
                'spatial_resolution': Config.SPATIAL_RESOLUTION,
                'max_bands': Config.MAX_BANDS
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/multispectral/bands', methods=['POST'])
def get_multispectral_bands():
    try:
        if 'image' not in request.files:
            return jsonify({'error': '没有上传图像文件'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        unique_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        save_path = os.path.join(current_app.config['UPLOAD_FOLDER'], f"{unique_id}_{filename}")
        file.save(save_path)
        
        try:
            import rasterio
            with rasterio.open(save_path) as src:
                band_info = {
                    'count': src.count,
                    'width': src.width,
                    'height': src.height,
                    'crs': str(src.crs) if src.crs else None,
                    'resolution': src.res if src.res else None,
                    'dtypes': src.dtypes,
                    'descriptions': src.descriptions
                }
                
                band_stats = []
                for band in range(1, src.count + 1):
                    data = src.read(band)
                    band_stats.append({
                        'band': band,
                        'min': float(np.min(data)),
                        'max': float(np.max(data)),
                        'mean': float(np.mean(data)),
                        'std': float(np.std(data))
                    })
                
                band_info['band_stats'] = band_stats
        
        except ImportError:
            image = multispectral_processor._read_with_cv2(save_path, None)[0]
            band_info = {
                'count': image.shape[2] if len(image.shape) == 3 else 1,
                'width': image.shape[1],
                'height': image.shape[0],
                'crs': None,
                'resolution': None
            }
        
        return jsonify({
            'success': True,
            'band_info': band_info
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
