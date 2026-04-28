import numpy as np
import tensorflow as tf
from typing import Tuple, Optional
from config import Config


class DataAugmentation:
    def __init__(
        self,
        image_size: Tuple[int, int] = Config.IMAGE_SIZE,
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        rotation_range: float = 20.0,
        zoom_range: Tuple[float, float] = (0.8, 1.2),
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2)
    ):
        self.image_size = image_size
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.rotation_range = rotation_range
        self.zoom_range = zoom_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
    
    def random_flip(
        self,
        image: tf.Tensor,
        mask: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        if self.horizontal_flip and tf.random.uniform(()) > 0.5:
            image = tf.image.flip_left_right(image)
            mask = tf.image.flip_left_right(mask)
        
        if self.vertical_flip and tf.random.uniform(()) > 0.5:
            image = tf.image.flip_up_down(image)
            mask = tf.image.flip_up_down(mask)
        
        return image, mask
    
    def random_rotation(
        self,
        image: tf.Tensor,
        mask: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        if self.rotation_range > 0:
            angle = tf.random.uniform(
                (), minval=-self.rotation_range, maxval=self.rotation_range
            )
            angle_rad = angle * np.pi / 180.0
            
            image = self._rotate_tensor(image, angle_rad)
            mask = self._rotate_tensor(mask, angle_rad, is_mask=True)
        
        return image, mask
    
    def _rotate_tensor(
        self,
        tensor: tf.Tensor,
        angle: tf.Tensor,
        is_mask: bool = False
    ) -> tf.Tensor:
        tensor = tf.expand_dims(tensor, 0)
        
        def _rotate(img):
            if is_mask:
                return tf.keras.preprocessing.image.apply_affine_transform(
                    img.numpy(), theta=angle.numpy() * 180 / np.pi,
                    fill_mode='nearest'
                )
            else:
                return tf.keras.preprocessing.image.apply_affine_transform(
                    img.numpy(), theta=angle.numpy() * 180 / np.pi,
                    fill_mode='reflect'
                )
        
        tensor = tf.py_function(_rotate, [tensor[0]], tf.float32)
        tensor = tf.ensure_shape(tensor, self.image_size + (tensor.shape[-1],))
        
        return tensor
    
    def random_zoom(
        self,
        image: tf.Tensor,
        mask: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        if self.zoom_range[0] != 1.0 or self.zoom_range[1] != 1.0:
            zoom_factor = tf.random.uniform(
                (), minval=self.zoom_range[0], maxval=self.zoom_range[1]
            )
            
            new_size = tf.cast(
                tf.cast(self.image_size, tf.float32) * zoom_factor,
                tf.int32
            )
            
            image = tf.image.resize(image, new_size)
            mask = tf.image.resize(mask, new_size, method='nearest')
            
            if zoom_factor > 1.0:
                offset_height = (new_size[0] - self.image_size[0]) // 2
                offset_width = (new_size[1] - self.image_size[1]) // 2
                image = tf.image.crop_to_bounding_box(
                    image, offset_height, offset_width,
                    self.image_size[0], self.image_size[1]
                )
                mask = tf.image.crop_to_bounding_box(
                    mask, offset_height, offset_width,
                    self.image_size[0], self.image_size[1]
                )
            else:
                image = tf.image.resize_with_crop_or_pad(
                    image, self.image_size[0], self.image_size[1]
                )
                mask = tf.image.resize_with_crop_or_pad(
                    mask, self.image_size[0], self.image_size[1]
                )
        
        return image, mask
    
    def random_brightness(self, image: tf.Tensor) -> tf.Tensor:
        if self.brightness_range[0] != 1.0 or self.brightness_range[1] != 1.0:
            delta = tf.random.uniform(
                (), minval=self.brightness_range[0] - 1.0,
                maxval=self.brightness_range[1] - 1.0
            )
            image = tf.image.adjust_brightness(image, delta)
            image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image
    
    def random_contrast(self, image: tf.Tensor) -> tf.Tensor:
        if self.contrast_range[0] != 1.0 or self.contrast_range[1] != 1.0:
            contrast_factor = tf.random.uniform(
                (), minval=self.contrast_range[0],
                maxval=self.contrast_range[1]
            )
            image = tf.image.adjust_contrast(image, contrast_factor)
            image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image
    
    def augment(
        self,
        image: tf.Tensor,
        mask: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        image, mask = self.random_flip(image, mask)
        image = self.random_brightness(image)
        image = self.random_contrast(image)
        
        return image, mask
    
    def get_augmentation_layer(self) -> tf.keras.Sequential:
        layers = []
        
        if self.horizontal_flip:
            layers.append(tf.keras.layers.RandomFlip('horizontal'))
        if self.vertical_flip:
            layers.append(tf.keras.layers.RandomFlip('vertical'))
        if self.rotation_range > 0:
            layers.append(tf.keras.layers.RandomRotation(self.rotation_range / 360.0))
        
        return tf.keras.Sequential(layers)


def create_augmentation_pipeline(
    image_size: Tuple[int, int] = Config.IMAGE_SIZE,
    **kwargs
) -> DataAugmentation:
    return DataAugmentation(image_size=image_size, **kwargs)


def apply_augmentation(
    dataset: tf.data.Dataset,
    augmentation: DataAugmentation
) -> tf.data.Dataset:
    def augment_fn(image, mask):
        image, mask = augmentation.augment(image, mask)
        return image, mask
    
    return dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
