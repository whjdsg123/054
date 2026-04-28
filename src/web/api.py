import os
import sys
import uuid
import json
import base64
import numpy as np
from datetime import datetime
from typing import Optional
from werkzeug.utils import secure_filename

from flask import Blueprint, request, jsonify, current_app

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config
from src.model.predict import ModelPredictor
from src.data.preprocessing import calculate_building_area, calculate_building_count
from src.utils.postprocessing import PostProcessor
from src.utils.geojson_generator import GeoJSONGenerator
from src.utils.evaluation import Evaluator
from src.utils.batch_processor import BatchProcessor
from src.utils.report_generator import ReportGenerator

api_bp = Blueprint('api', __name__)

predictor: Optional[ModelPredictor] = None
post_processor = PostProcessor()
geojson_generator = GeoJSONGenerator()
evaluator = Evaluator()


def get_predictor() -> ModelPredictor:
    global predictor
    if predictor is None:
        model_files = [f for f in os.listdir(Config.SAVED_MODELS_DIR) if f.endswith('.h5')]
        if model_files:
            model_path = os.path.join(Config.SAVED_MODELS_DIR, sorted(model_files)[-1])
            predictor = ModelPredictor(model_path=model_path)
        else:
            from src.model.unet import build_unet
            predictor = ModelPredictor()
            predictor.model = build_unet()
            print("警告: 未找到训练好的模型，使用随机初始化的模型")
    return predictor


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
        
        predictor_instance = get_predictor()
        binary_mask, raw_prediction, original_image = predictor_instance.predict_from_file(
            upload_path, threshold=threshold, return_raw=True
        )
        
        original_binary = binary_mask.copy()
        
        if apply_morphology:
            binary_mask = post_processor.morphological_closing(binary_mask, kernel_size=kernel_size)
            binary_mask = post_processor.remove_small_objects(binary_mask, min_size=100)
        
        overlay = predictor_instance.preprocessor.overlay_mask(original_image, binary_mask)
        
        area = calculate_building_area(binary_mask, Config.SPATIAL_RESOLUTION)
        building_count = calculate_building_count(binary_mask)
        
        result_id = unique_id
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], result_id)
        os.makedirs(result_dir, exist_ok=True)
        
        original_path = os.path.join(result_dir, 'original.png')
        mask_path = os.path.join(result_dir, 'mask.png')
        overlay_path = os.path.join(result_dir, 'overlay.png')
        geojson_path = os.path.join(result_dir, 'buildings.geojson')
        
        predictor_instance.preprocessor.save_image(original_path, original_image)
        predictor_instance.preprocessor.save_image(mask_path, binary_mask)
        predictor_instance.preprocessor.save_image(overlay_path, overlay)
        
        contours = post_processor.extract_contours(binary_mask)
        geojson_data = geojson_generator.contours_to_geojson(contours, original_image.shape[:2])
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
                'kernel_size': kernel_size
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/result-image/<result_id>/<image_type>', methods=['GET'])
def get_result_image(result_id, image_type):
    result_dir = os.path.join(current_app.config['RESULT_FOLDER'], result_id)
    
    image_files = {
        'original': 'original.png',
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
        
        predictor_instance = get_predictor()
        result = predictor_instance.evaluate_with_ground_truth(
            image_path, mask_path, threshold=threshold
        )
        
        overlay = predictor_instance.preprocessor.overlay_mask(result['original_image'], result['prediction'])
        
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], unique_id)
        os.makedirs(result_dir, exist_ok=True)
        
        predictor_instance.preprocessor.save_image(os.path.join(result_dir, 'overlay.png'), overlay)
        predictor_instance.preprocessor.save_image(os.path.join(result_dir, 'prediction.png'), result['prediction'])
        predictor_instance.preprocessor.save_image(os.path.join(result_dir, 'ground_truth.png'), result['ground_truth'])
        
        return jsonify({
            'success': True,
            'result_id': unique_id,
            'metrics': result['metrics'],
            'statistics': {
                'building_count': result['building_count'],
                'total_area': result['building_area']
            },
            'images': {
                'overlay': f'/api/result-image/{unique_id}/overlay',
                'prediction': f'/api/result-image/{unique_id}/prediction',
                'ground_truth': f'/api/result-image/{unique_id}/ground_truth'
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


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
        
        image_paths = []
        for file in files:
            if file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_path = os.path.join(batch_dir, filename)
                file.save(save_path)
                image_paths.append(save_path)
        
        if not image_paths:
            return jsonify({'error': '没有有效的图像文件'}), 400
        
        threshold = float(request.form.get('threshold', 0.5))
        apply_morphology = request.form.get('apply_morphology', 'true').lower() == 'true'
        kernel_size = int(request.form.get('kernel_size', 3))
        
        predictor_instance = get_predictor()
        batch_processor = BatchProcessor(predictor_instance, post_processor)
        
        results = batch_processor.process_batch(
            image_paths,
            threshold=threshold,
            apply_morphology=apply_morphology,
            kernel_size=kernel_size
        )
        
        result_dir = os.path.join(current_app.config['RESULT_FOLDER'], batch_id)
        os.makedirs(result_dir, exist_ok=True)
        
        saved_results = []
        all_areas = []
        all_counts = []
        
        for result in results:
            if 'error' in result:
                saved_results.append({
                    'filename': result['image_path'],
                    'error': result['error']
                })
                continue
            
            base_name = os.path.splitext(os.path.basename(result['image_path']))[0]
            image_result_dir = os.path.join(result_dir, base_name)
            os.makedirs(image_result_dir, exist_ok=True)
            
            predictor_instance.preprocessor.save_image(
                os.path.join(image_result_dir, 'mask.png'),
                result['binary_mask']
            )
            predictor_instance.preprocessor.save_image(
                os.path.join(image_result_dir, 'overlay.png'),
                result['overlay']
            )
            
            contours = post_processor.extract_contours(result['binary_mask'])
            geojson_data = geojson_generator.contours_to_geojson(
                contours, result['original_image'].shape[:2]
            )
            geojson_generator.save_geojson(
                geojson_data,
                os.path.join(image_result_dir, 'buildings.geojson')
            )
            
            saved_results.append({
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
            })
            
            all_areas.append(result['building_area'])
            all_counts.append(result['building_count'])
        
        statistics = {
            'total_images': len(saved_results),
            'total_buildings': sum(all_counts),
            'total_area': sum(all_areas),
            'avg_buildings_per_image': np.mean(all_counts) if all_counts else 0,
            'avg_area_per_image': np.mean(all_areas) if all_areas else 0
        }
        
        report_generator = ReportGenerator()
        report_path = report_generator.generate_report(
            saved_results,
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
            return jsonify({'error': '报告不存在'}), 404
        from flask import send_file
        return send_file(report_path, mimetype='application/pdf', as_attachment=True)
    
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
        model_files = [f for f in os.listdir(Config.SAVED_MODELS_DIR) if f.endswith('.h5')]
        
        return jsonify({
            'models_available': len(model_files),
            'models': sorted(model_files),
            'config': {
                'image_size': Config.IMAGE_SIZE,
                'input_channels': Config.INPUT_CHANNELS,
                'num_classes': Config.NUM_CLASSES,
                'spatial_resolution': Config.SPATIAL_RESOLUTION
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
