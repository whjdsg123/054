import numpy as np
from typing import Dict, List, Tuple, Optional
from src.model.metrics import calculate_metrics, calculate_batch_metrics


class Evaluator:
    def __init__(self):
        pass
    
    def evaluate_single(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        if len(prediction.shape) == 3:
            prediction = prediction[..., 0] if prediction.shape[2] == 1 else prediction
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth[..., 0] if ground_truth.shape[2] == 1 else ground_truth
        
        pred_binary = (prediction > 127).astype(np.float32) if prediction.max() > 1 else prediction
        gt_binary = (ground_truth > 127).astype(np.float32) if ground_truth.max() > 1 else ground_truth
        
        return calculate_metrics(gt_binary, pred_binary, threshold)
    
    def evaluate_batch(
        self,
        predictions: List[np.ndarray],
        ground_truths: List[np.ndarray],
        threshold: float = 0.5
    ) -> Dict[str, Tuple[float, float]]:
        pred_binaries = []
        gt_binaries = []
        
        for pred, gt in zip(predictions, ground_truths):
            if len(pred.shape) == 3:
                pred = pred[..., 0] if pred.shape[2] == 1 else pred
            if len(gt.shape) == 3:
                gt = gt[..., 0] if gt.shape[2] == 1 else gt
            
            pred_binary = (pred > 127).astype(np.float32) if pred.max() > 1 else pred
            gt_binary = (gt > 127).astype(np.float32) if gt.max() > 1 else gt
            
            pred_binaries.append(pred_binary)
            gt_binaries.append(gt_binary)
        
        return calculate_batch_metrics(gt_binaries, pred_binaries, threshold)
    
    def calculate_confusion_matrix(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, int]:
        if len(prediction.shape) == 3:
            prediction = prediction[..., 0] if prediction.shape[2] == 1 else prediction
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth[..., 0] if ground_truth.shape[2] == 1 else ground_truth
        
        pred_binary = (prediction > threshold).astype(np.float32) if prediction.max() <= 1 else (prediction > 127).astype(np.float32)
        gt_binary = (ground_truth > threshold).astype(np.float32) if ground_truth.max() <= 1 else (ground_truth > 127).astype(np.float32)
        
        pred_flat = pred_binary.flatten()
        gt_flat = gt_binary.flatten()
        
        tp = int(np.sum((pred_flat == 1) & (gt_flat == 1)))
        tn = int(np.sum((pred_flat == 0) & (gt_flat == 0)))
        fp = int(np.sum((pred_flat == 1) & (gt_flat == 0)))
        fn = int(np.sum((pred_flat == 0) & (gt_flat == 1)))
        
        return {
            'true_positives': tp,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    def precision_recall_curve(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        num_thresholds: int = 100
    ) -> Dict[str, List[float]]:
        if len(prediction.shape) == 3:
            prediction = prediction[..., 0] if prediction.shape[2] == 1 else prediction
        if len(ground_truth.shape) == 3:
            ground_truth = ground_truth[..., 0] if ground_truth.shape[2] == 1 else ground_truth
        
        if prediction.max() > 1:
            prediction = prediction.astype(np.float32) / 255.0
        if ground_truth.max() > 1:
            ground_truth = ground_truth.astype(np.float32) / 255.0
        
        pred_flat = prediction.flatten()
        gt_flat = ground_truth.flatten()
        
        thresholds = np.linspace(0, 1, num_thresholds)
        precisions = []
        recalls = []
        f1_scores = []
        
        for threshold in thresholds:
            pred_binary = (pred_flat > threshold).astype(np.float32)
            
            tp = np.sum((pred_binary == 1) & (gt_flat == 1))
            fp = np.sum((pred_binary == 1) & (gt_flat == 0))
            fn = np.sum((pred_binary == 0) & (gt_flat == 1))
            
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)
            f1 = 2 * precision * recall / (precision + recall + 1e-7)
            
            precisions.append(float(precision))
            recalls.append(float(recall))
            f1_scores.append(float(f1))
        
        return {
            'thresholds': thresholds.tolist(),
            'precisions': precisions,
            'recalls': recalls,
            'f1_scores': f1_scores
        }
    
    def calculate_iou_per_class(
        self,
        prediction: np.ndarray,
        ground_truth: np.ndarray,
        num_classes: int = 2
    ) -> Dict[str, float]:
        ious = {}
        
        for class_idx in range(num_classes):
            if num_classes == 2:
                if class_idx == 0:
                    pred_class = (prediction <= 0.5).astype(np.float32) if prediction.max() <= 1 else (prediction <= 127).astype(np.float32)
                    gt_class = (ground_truth <= 0.5).astype(np.float32) if ground_truth.max() <= 1 else (ground_truth <= 127).astype(np.float32)
                else:
                    pred_class = (prediction > 0.5).astype(np.float32) if prediction.max() <= 1 else (prediction > 127).astype(np.float32)
                    gt_class = (ground_truth > 0.5).astype(np.float32) if ground_truth.max() <= 1 else (ground_truth > 127).astype(np.float32)
            else:
                pred_class = (prediction == class_idx).astype(np.float32)
                gt_class = (ground_truth == class_idx).astype(np.float32)
            
            intersection = np.sum(pred_class * gt_class)
            union = np.sum(pred_class) + np.sum(gt_class) - intersection
            
            iou = (intersection + 1e-7) / (union + 1e-7)
            ious[f'class_{class_idx}_iou'] = float(iou)
        
        ious['mean_iou'] = float(np.mean(list(ious.values())))
        
        return ious
    
    def generate_evaluation_report(
        self,
        predictions: List[np.ndarray],
        ground_truths: List[np.ndarray],
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        batch_metrics = self.evaluate_batch(predictions, ground_truths, threshold)
        
        all_metrics = []
        for pred, gt in zip(predictions, ground_truths):
            metrics = self.evaluate_single(pred, gt, threshold)
            all_metrics.append(metrics)
        
        individual_results = []
        for i, metrics in enumerate(all_metrics):
            individual_results.append({
                'index': i,
                'metrics': metrics
            })
        
        best_iou = max(all_metrics, key=lambda x: x['iou'])['iou']
        worst_iou = min(all_metrics, key=lambda x: x['iou'])['iou']
        best_idx = max(range(len(all_metrics)), key=lambda i: all_metrics[i]['iou'])
        worst_idx = min(range(len(all_metrics)), key=lambda i: all_metrics[i]['iou'])
        
        return {
            'summary': {
                'total_samples': len(predictions),
                'threshold': threshold,
                'mean_metrics': {k: v[0] for k, v in batch_metrics.items()},
                'std_metrics': {k: v[1] for k, v in batch_metrics.items()}
            },
            'best_result': {
                'index': best_idx,
                'iou': best_iou
            },
            'worst_result': {
                'index': worst_idx,
                'iou': worst_iou
            },
            'individual_results': individual_results
        }
