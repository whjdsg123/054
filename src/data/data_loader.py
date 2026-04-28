import os
import glob
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Optional
from config import Config


class DataLoader:
    def __init__(
        self,
        image_size: Tuple[int, int] = Config.IMAGE_SIZE,
        input_channels: int = Config.INPUT_CHANNELS,
        num_classes: int = Config.NUM_CLASSES
    ):
        self.image_size = image_size
        self.input_channels = input_channels
        self.num_classes = num_classes
    
    def load_image(self, image_path: str, is_mask: bool = False) -> np.ndarray:
        image = tf.io.read_file(image_path)
        
        if is_mask:
            image = tf.image.decode_png(image, channels=1)
        else:
            image = tf.image.decode_image(image, channels=self.input_channels, expand_animations=False)
        
        image = tf.image.resize(image, self.image_size, method='bilinear')
        image = tf.cast(image, tf.float32)
        
        if not is_mask:
            image = image / 255.0
        else:
            image = tf.where(image > 0.5, 1.0, 0.0)
        
        return image.numpy()
    
    def load_dataset(
        self,
        images_dir: str,
        masks_dir: str,
        batch_size: int = Config.BATCH_SIZE,
        shuffle: bool = True,
        augment: bool = False
    ) -> tf.data.Dataset:
        image_paths = sorted(glob.glob(os.path.join(images_dir, '*')))
        mask_paths = sorted(glob.glob(os.path.join(masks_dir, '*')))
        
        if len(image_paths) != len(mask_paths):
            raise ValueError(f"图像数量 ({len(image_paths)}) 与掩膜数量 ({len(mask_paths)}) 不匹配")
        
        print(f"加载数据集: {len(image_paths)} 张图像")
        
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
        
        def load_and_preprocess(image_path, mask_path):
            image = tf.io.read_file(image_path)
            mask = tf.io.read_file(mask_path)
            
            image = tf.image.decode_image(image, channels=self.input_channels, expand_animations=False)
            mask = tf.image.decode_png(mask, channels=1)
            
            image = tf.image.resize(image, self.image_size, method='bilinear')
            mask = tf.image.resize(mask, self.image_size, method='nearest')
            
            image = tf.cast(image, tf.float32) / 255.0
            mask = tf.cast(mask, tf.float32)
            mask = tf.where(mask > 0.5, 1.0, 0.0)
            
            return image, mask
        
        dataset = dataset.map(
            load_and_preprocess,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(image_paths))
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def load_single_image(self, image_path: str) -> Tuple[np.ndarray, Tuple[int, int]]:
        image = tf.io.read_file(image_path)
        image = tf.image.decode_image(image, channels=self.input_channels, expand_animations=False)
        
        original_shape = tf.shape(image).numpy()[:2]
        
        resized_image = tf.image.resize(image, self.image_size, method='bilinear')
        resized_image = tf.cast(resized_image, tf.float32) / 255.0
        
        return resized_image.numpy(), tuple(original_shape)
    
    def load_images_from_directory(
        self,
        directory: str,
        batch_size: int = 1
    ) -> Tuple[tf.data.Dataset, List[str]]:
        image_paths = sorted(glob.glob(os.path.join(directory, '*')))
        image_paths = [p for p in image_paths if self._is_allowed_file(p)]
        
        if len(image_paths) == 0:
            raise ValueError(f"目录中没有找到有效的图像文件: {directory}")
        
        print(f"加载 {len(image_paths)} 张图像")
        
        def load_image(path):
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=self.input_channels, expand_animations=False)
            image = tf.image.resize(image, self.image_size, method='bilinear')
            image = tf.cast(image, tf.float32) / 255.0
            return image
        
        dataset = tf.data.Dataset.from_tensor_slices(image_paths)
        dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset, image_paths
    
    def _is_allowed_file(self, filename: str) -> bool:
        ext = os.path.splitext(filename)[1].lower().lstrip('.')
        return ext in Config.ALLOWED_EXTENSIONS


def create_train_val_datasets(
    train_images_dir: str,
    train_masks_dir: str,
    val_images_dir: Optional[str] = None,
    val_masks_dir: Optional[str] = None,
    validation_split: float = Config.VALIDATION_SPLIT,
    batch_size: int = Config.BATCH_SIZE,
    image_size: Tuple[int, int] = Config.IMAGE_SIZE
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    loader = DataLoader(image_size=image_size)
    
    if val_images_dir and val_masks_dir and os.path.exists(val_images_dir):
        train_dataset = loader.load_dataset(
            train_images_dir, train_masks_dir,
            batch_size=batch_size, shuffle=True
        )
        val_dataset = loader.load_dataset(
            val_images_dir, val_masks_dir,
            batch_size=batch_size, shuffle=False
        )
    else:
        full_dataset = loader.load_dataset(
            train_images_dir, train_masks_dir,
            batch_size=batch_size, shuffle=True
        )
        
        total_samples = len(list(full_dataset))
        val_size = int(total_samples * validation_split)
        
        val_dataset = full_dataset.take(val_size)
        train_dataset = full_dataset.skip(val_size)
    
    return train_dataset, val_dataset
