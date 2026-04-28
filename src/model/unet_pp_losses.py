import tensorflow as tf
from tensorflow.keras import backend as K
from typing import List, Dict, Any, Callable


class UNetPlusPlusLosses:
    @staticmethod
    def deep_supervision_loss(
        y_true: tf.Tensor,
        y_pred_list: List[tf.Tensor],
        weights: List[float] = None,
        base_loss_fn: Callable = None
    ) -> tf.Tensor:
        if weights is None:
            weights = [0.2, 0.2, 0.2, 0.4]
        
        if base_loss_fn is None:
            base_loss_fn = UNetPlusPlusLosses.bce_dice_loss
        
        if not isinstance(y_pred_list, (list, tuple)):
            y_pred_list = [y_pred_list]
        
        total_loss = 0.0
        num_outputs = min(len(y_pred_list), len(weights))
        
        for i in range(num_outputs):
            loss = base_loss_fn(y_true, y_pred_list[i])
            total_loss += weights[i] * loss
        
        return total_loss
    
    @staticmethod
    def bce_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        
        bce = K.binary_crossentropy(y_true_f, y_pred)
        
        y_true_flat = K.flatten(y_true_f)
        y_pred_flat = K.flatten(y_pred)
        
        intersection = K.sum(y_true_flat * y_pred_flat)
        union = K.sum(y_true_flat) + K.sum(y_pred_flat)
        smooth = 1.0
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice
        
        return K.mean(bce) + dice_loss
    
    @staticmethod
    def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        y_true_flat = K.flatten(y_true_f)
        y_pred_flat = K.flatten(y_pred)
        
        intersection = K.sum(y_true_flat * y_pred_flat)
        union = K.sum(y_true_flat) + K.sum(y_pred_flat)
        smooth = 1.0
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice
    
    @staticmethod
    def iou_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        y_true_flat = K.flatten(y_true_f)
        y_pred_flat = K.flatten(y_pred)
        
        intersection = K.sum(y_true_flat * y_pred_flat)
        union = K.sum(y_true_flat) + K.sum(y_pred_flat) - intersection
        smooth = 1.0
        
        iou = (intersection + smooth) / (union + smooth)
        return 1.0 - iou
    
    @staticmethod
    def focal_loss(
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        alpha: float = 0.25,
        gamma: float = 2.0
    ) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        
        bce = K.binary_crossentropy(y_true_f, y_pred)
        bce_exp = K.exp(-bce)
        
        focal_loss_value = alpha * K.pow((1 - bce_exp), gamma) * bce
        return K.mean(focal_loss_value)
    
    @staticmethod
    def tversky_loss(
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        alpha: float = 0.7,
        beta: float = 0.3
    ) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        y_true_flat = K.flatten(y_true_f)
        y_pred_flat = K.flatten(y_pred)
        
        true_pos = K.sum(y_true_flat * y_pred_flat)
        false_neg = K.sum(y_true_flat * (1 - y_pred_flat))
        false_pos = K.sum((1 - y_true_flat) * y_pred_flat)
        smooth = 1.0
        
        tversky = (true_pos + smooth) / (
            true_pos + alpha * false_neg + beta * false_pos + smooth
        )
        return 1.0 - tversky
    
    @staticmethod
    def combo_loss(
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        alpha: float = 0.5
    ) -> tf.Tensor:
        y_true_f = K.cast(y_true, tf.float32)
        bce = K.binary_crossentropy(y_true_f, y_pred)
        
        y_true_flat = K.flatten(y_true_f)
        y_pred_flat = K.flatten(y_pred)
        
        intersection = K.sum(y_true_flat * y_pred_flat)
        union = K.sum(y_true_flat) + K.sum(y_pred_flat)
        smooth = 1.0
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice
        
        return alpha * K.mean(bce) + (1 - alpha) * dice_loss


def create_deep_supervision_loss(
    weights: List[float] = None,
    loss_type: str = 'bce_dice'
) -> Callable:
    if weights is None:
        weights = [0.2, 0.2, 0.2, 0.4]
    
    loss_fns = {
        'bce_dice': UNetPlusPlusLosses.bce_dice_loss,
        'dice': UNetPlusPlusLosses.dice_loss,
        'iou': UNetPlusPlusLosses.iou_loss,
        'focal': UNetPlusPlusLosses.focal_loss,
        'tversky': UNetPlusPlusLosses.tversky_loss,
        'combo': UNetPlusPlusLosses.combo_loss
    }
    
    base_loss = loss_fns.get(loss_type, UNetPlusPlusLosses.bce_dice_loss)
    
    def deep_supervision_loss_wrapper(y_true, y_pred):
        return UNetPlusPlusLosses.deep_supervision_loss(
            y_true, y_pred, weights, base_loss
        )
    
    return deep_supervision_loss_wrapper


def get_unet_pp_metrics() -> List[Dict[str, Any]]:
    from src.model.metrics import Metrics
    
    metrics_config = [
        {'name': 'output1_iou', 'fn': Metrics.iou},
        {'name': 'output1_dice', 'fn': Metrics.dice_coef},
        {'name': 'output2_iou', 'fn': Metrics.iou},
        {'name': 'output2_dice', 'fn': Metrics.dice_coef},
        {'name': 'output3_iou', 'fn': Metrics.iou},
        {'name': 'output3_dice', 'fn': Metrics.dice_coef},
        {'name': 'output4_iou', 'fn': Metrics.iou},
        {'name': 'output4_dice', 'fn': Metrics.dice_coef},
    ]
    
    return metrics_config


class DeepSupervisionCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data=None):
        super(DeepSupervisionCallback, self).__init__()
        self.validation_data = validation_data
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        
        output_losses = []
        output_ious = []
        output_dices = []
        
        for key in logs.keys():
            if 'output' in key and 'loss' in key:
                output_losses.append((key, logs[key]))
            elif 'output' in key and 'iou' in key:
                output_ious.append((key, logs[key]))
            elif 'output' in key and 'dice' in key:
                output_dices.append((key, logs[key]))
        
        if output_ious:
            best_iou = max(output_ious, key=lambda x: x[1])
            print(f"\n  最佳输出层 IoU: {best_iou[0]} = {best_iou[1]:.4f}")
        
        if output_dices:
            best_dice = max(output_dices, key=lambda x: x[1])
            print(f"  最佳输出层 Dice: {best_dice[0]} = {best_dice[1]:.4f}")
