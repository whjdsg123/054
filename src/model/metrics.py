import tensorflow as tf
from tensorflow.keras import backend as K
from typing import Dict, Tuple, Optional
import numpy as np


class Metrics:
    @staticmethod
    def iou(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        intersection = K.sum(y_true_f * y_pred_f)
        union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
        
        return (intersection + smooth) / (union + smooth)
    
    @staticmethod
    def dice_coef(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        intersection = K.sum(y_true_f * y_pred_f)
        union = K.sum(y_true_f) + K.sum(y_pred_f)
        
        return (2.0 * intersection + smooth) / (union + smooth)
    
    @staticmethod
    def precision(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        true_positives = K.sum(y_true_f * y_pred_f)
        predicted_positives = K.sum(y_pred_f)
        
        return (true_positives + smooth) / (predicted_positives + smooth)
    
    @staticmethod
    def recall(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        true_positives = K.sum(y_true_f * y_pred_f)
        actual_positives = K.sum(y_true_f)
        
        return (true_positives + smooth) / (actual_positives + smooth)
    
    @staticmethod
    def f1_score(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        prec = Metrics.precision(y_true, y_pred)
        rec = Metrics.recall(y_true, y_pred)
        return 2.0 * (prec * rec) / (prec + rec + K.epsilon())
    
    @staticmethod
    def accuracy(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        correct = K.sum(K.cast(K.equal(y_true_f, y_pred_f), tf.float32))
        total = K.cast(K.shape(y_true_f)[0], tf.float32)
        
        return correct / total
    
    @staticmethod
    def specificity(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(K.cast(y_pred > 0.5, tf.float32))
        
        true_negatives = K.sum((1 - y_true_f) * (1 - y_pred_f))
        actual_negatives = K.sum(1 - y_true_f)
        
        return (true_negatives + smooth) / (actual_negatives + smooth)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    y_true_flat = y_true.flatten().astype(np.float32)
    y_pred_flat = y_pred.flatten().astype(np.float32)
    y_pred_binary = (y_pred_flat > threshold).astype(np.float32)
    
    tp = np.sum(y_true_flat * y_pred_binary)
    fp = np.sum((1 - y_true_flat) * y_pred_binary)
    fn = np.sum(y_true_flat * (1 - y_pred_binary))
    tn = np.sum((1 - y_true_flat) * (1 - y_pred_binary))
    
    smooth = 1e-7
    
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    f1 = 2 * precision * recall / (precision + recall + smooth)
    accuracy = (tp + tn) / (tp + tn + fp + fn + smooth)
    specificity = (tn + smooth) / (tn + fp + smooth)
    
    return {
        'iou': float(iou),
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'accuracy': float(accuracy),
        'specificity': float(specificity),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_negatives': int(tn)
    }


def calculate_batch_metrics(
    y_true_list: list,
    y_pred_list: list,
    threshold: float = 0.5
) -> Dict[str, Tuple[float, float]]:
    all_metrics = []
    
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        metrics = calculate_metrics(y_true, y_pred, threshold)
        all_metrics.append(metrics)
    
    metric_keys = ['iou', 'dice', 'precision', 'recall', 'f1_score', 'accuracy', 'specificity']
    results = {}
    
    for key in metric_keys:
        values = [m[key] for m in all_metrics]
        mean = np.mean(values)
        std = np.std(values)
        results[key] = (float(mean), float(std))
    
    return results


def get_metric_functions() -> list:
    return [
        Metrics.iou,
        Metrics.dice_coef,
        Metrics.precision,
        Metrics.recall,
        Metrics.f1_score,
        Metrics.accuracy
    ]
