import os
import sys
import datetime
from typing import Optional, Dict, Any

import tensorflow as tf
from tensorflow.keras import callbacks, optimizers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import Config
from src.model.unet import build_unet, build_unet_plus_plus
from src.model.losses import get_loss_function
from src.model.metrics import get_metric_functions
from src.data.data_loader import create_train_val_datasets, DataLoader


class ModelTrainer:
    def __init__(
        self,
        model_type: str = 'unet',
        image_size: tuple = Config.IMAGE_SIZE,
        input_channels: int = Config.INPUT_CHANNELS,
        num_classes: int = Config.NUM_CLASSES,
        filters: int = 64,
        dropout_rate: float = 0.1,
        batch_norm: bool = True
    ):
        self.model_type = model_type
        self.image_size = image_size
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.filters = filters
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm
        self.model = None
        self.history = None
    
    def build_model(self) -> tf.keras.Model:
        input_shape = (self.image_size[0], self.image_size[1], self.input_channels)
        
        if self.model_type == 'unet':
            self.model = build_unet(
                input_size=input_shape,
                num_classes=self.num_classes,
                filters=self.filters,
                dropout_rate=self.dropout_rate,
                batch_norm=self.batch_norm
            )
        elif self.model_type == 'unet++':
            self.model = build_unet_plus_plus(
                input_size=input_shape,
                num_classes=self.num_classes,
                filters=self.filters,
                dropout_rate=self.dropout_rate,
                batch_norm=self.batch_norm
            )
        else:
            raise ValueError(f"未知的模型类型: {self.model_type}")
        
        return self.model
    
    def compile_model(
        self,
        learning_rate: float = Config.LEARNING_RATE,
        loss_function: str = 'bce_dice',
        optimizer_name: str = 'adam'
    ):
        if self.model is None:
            self.build_model()
        
        if optimizer_name == 'adam':
            optimizer = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name == 'rmsprop':
            optimizer = optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer_name == 'sgd':
            optimizer = optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        else:
            optimizer = optimizers.Adam(learning_rate=learning_rate)
        
        loss = get_loss_function(loss_function)
        metrics = get_metric_functions()
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        print("模型编译完成")
        print(f"优化器: {optimizer_name}, 学习率: {learning_rate}")
        print(f"损失函数: {loss_function}")
    
    def get_callbacks(
        self,
        save_dir: str,
        model_name: str = 'unet_model',
        monitor: str = 'val_iou',
        mode: str = 'max',
        patience: int = 15,
        reduce_lr_patience: int = 5,
        min_lr: float = 1e-7
    ) -> list:
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        
        checkpoint_path = os.path.join(
            save_dir,
            f"{model_name}_{timestamp}_best.h5"
        )
        
        checkpoint = callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        
        early_stopping = callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode=mode,
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=1
        )
        
        log_dir = os.path.join(save_dir, 'logs', f"{model_name}_{timestamp}")
        tensorboard = callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
        
        csv_logger = callbacks.CSVLogger(
            os.path.join(save_dir, f"{model_name}_{timestamp}_training.log")
        )
        
        return [checkpoint, early_stopping, reduce_lr, tensorboard, csv_logger]
    
    def train(
        self,
        train_images_dir: str,
        train_masks_dir: str,
        val_images_dir: Optional[str] = None,
        val_masks_dir: Optional[str] = None,
        epochs: int = Config.EPOCHS,
        batch_size: int = Config.BATCH_SIZE,
        validation_split: float = Config.VALIDATION_SPLIT,
        save_dir: str = Config.SAVED_MODELS_DIR,
        model_name: str = 'unet_model',
        monitor: str = 'val_iou',
        mode: str = 'max'
    ) -> Dict[str, Any]:
        print("=" * 60)
        print("开始训练模型")
        print("=" * 60)
        
        train_dataset, val_dataset = create_train_val_datasets(
            train_images_dir=train_images_dir,
            train_masks_dir=train_masks_dir,
            val_images_dir=val_images_dir,
            val_masks_dir=val_masks_dir,
            validation_split=validation_split,
            batch_size=batch_size,
            image_size=self.image_size
        )
        
        callbacks_list = self.get_callbacks(
            save_dir=save_dir,
            model_name=model_name,
            monitor=monitor,
            mode=mode
        )
        
        print(f"训练轮数: {epochs}")
        print(f"批次大小: {batch_size}")
        
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        final_model_path = os.path.join(save_dir, f"{model_name}_{timestamp}_final.h5")
        self.model.save(final_model_path)
        print(f"最终模型已保存到: {final_model_path}")
        
        return {
            'history': self.history.history,
            'final_model_path': final_model_path,
            'epochs_trained': len(self.history.history['loss'])
        }
    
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
        print(f"模型已加载: {model_path}")
    
    def evaluate(
        self,
        test_images_dir: str,
        test_masks_dir: str,
        batch_size: int = Config.BATCH_SIZE
    ) -> Dict[str, float]:
        if self.model is None:
            raise ValueError("模型未加载或未训练")
        
        loader = DataLoader(image_size=self.image_size)
        test_dataset = loader.load_dataset(
            test_images_dir,
            test_masks_dir,
            batch_size=batch_size,
            shuffle=False
        )
        
        results = self.model.evaluate(test_dataset, verbose=1)
        metrics_dict = dict(zip(self.model.metrics_names, results))
        
        print("=" * 60)
        print("测试集评估结果:")
        for name, value in metrics_dict.items():
            print(f"  {name}: {value:.4f}")
        print("=" * 60)
        
        return metrics_dict


def train_model(
    epochs: int = Config.EPOCHS,
    batch_size: int = Config.BATCH_SIZE,
    model_path: Optional[str] = None,
    model_type: str = 'unet',
    learning_rate: float = Config.LEARNING_RATE,
    loss_function: str = 'bce_dice'
):
    trainer = ModelTrainer(model_type=model_type)
    
    if model_path and os.path.exists(model_path):
        trainer.load_model(model_path)
    else:
        trainer.build_model()
        trainer.compile_model(
            learning_rate=learning_rate,
            loss_function=loss_function
        )
    
    trainer.model.summary()
    
    train_images_dir = os.path.join(Config.TRAIN_DIR, 'images')
    train_masks_dir = os.path.join(Config.TRAIN_DIR, 'masks')
    val_images_dir = os.path.join(Config.VAL_DIR, 'images')
    val_masks_dir = os.path.join(Config.VAL_DIR, 'masks')
    
    has_val_data = os.path.exists(val_images_dir) and len(os.listdir(val_images_dir)) > 0
    
    if has_val_data:
        result = trainer.train(
            train_images_dir=train_images_dir,
            train_masks_dir=train_masks_dir,
            val_images_dir=val_images_dir,
            val_masks_dir=val_masks_dir,
            epochs=epochs,
            batch_size=batch_size
        )
    else:
        result = trainer.train(
            train_images_dir=train_images_dir,
            train_masks_dir=train_masks_dir,
            epochs=epochs,
            batch_size=batch_size
        )
    
    print("训练完成!")
    print(f"最终模型保存位置: {result['final_model_path']}")
    print(f"训练轮数: {result['epochs_trained']}")
    
    return result


if __name__ == '__main__':
    train_model()
