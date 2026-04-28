import tensorflow as tf
from tensorflow.keras import backend as K
from typing import Callable


class LossFunctions:
    @staticmethod
    def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(y_pred)
        
        intersection = K.sum(y_true_f * y_pred_f)
        union = K.sum(y_true_f) + K.sum(y_pred_f)
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice
    
    @staticmethod
    def iou_loss(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(y_pred)
        
        intersection = K.sum(y_true_f * y_pred_f)
        union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        return 1.0 - iou
    
    @staticmethod
    def bce_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        bce = K.binary_crossentropy(K.cast(y_true, tf.float32), y_pred)
        dice = LossFunctions.dice_loss(y_true, y_pred)
        return bce + dice
    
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
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0
    ) -> tf.Tensor:
        y_true_f = K.flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.flatten(y_pred)
        
        true_pos = K.sum(y_true_f * y_pred_f)
        false_neg = K.sum(y_true_f * (1 - y_pred_f))
        false_pos = K.sum((1 - y_true_f) * y_pred_f)
        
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
        bce = K.binary_crossentropy(K.cast(y_true, tf.float32), y_pred)
        dice = LossFunctions.dice_loss(y_true, y_pred)
        return alpha * bce + (1 - alpha) * dice


class CategoricalLossFunctions:
    @staticmethod
    def dice_loss_categorical(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1.0) -> tf.Tensor:
        y_true_f = K.batch_flatten(K.cast(y_true, tf.float32))
        y_pred_f = K.batch_flatten(y_pred)
        
        intersection = K.sum(y_true_f * y_pred_f, axis=-1)
        union = K.sum(y_true_f, axis=-1) + K.sum(y_pred_f, axis=-1)
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return K.mean(1.0 - dice)
    
    @staticmethod
    def ce_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        ce = K.categorical_crossentropy(K.cast(y_true, tf.float32), y_pred)
        dice = CategoricalLossFunctions.dice_loss_categorical(y_true, y_pred)
        return K.mean(ce) + dice


def get_loss_function(loss_name: str = 'bce_dice') -> Callable:
    loss_functions = {
        'dice': LossFunctions.dice_loss,
        'iou': LossFunctions.iou_loss,
        'bce': 'binary_crossentropy',
        'bce_dice': LossFunctions.bce_dice_loss,
        'focal': LossFunctions.focal_loss,
        'tversky': LossFunctions.tversky_loss,
        'combo': LossFunctions.combo_loss,
        'dice_categorical': CategoricalLossFunctions.dice_loss_categorical,
        'ce_dice': CategoricalLossFunctions.ce_dice_loss,
        'ce': 'categorical_crossentropy'
    }
    
    if loss_name not in loss_functions:
        raise ValueError(f"未知的损失函数: {loss_name}. 可用的损失函数: {list(loss_functions.keys())}")
    
    return loss_functions[loss_name]
