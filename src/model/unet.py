import tensorflow as tf
from tensorflow.keras import layers, models
from typing import Tuple, Optional
from config import Config


class UNet:
    def __init__(
        self,
        input_size: Tuple[int, int, int] = (Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1], Config.INPUT_CHANNELS),
        num_classes: int = Config.NUM_CLASSES,
        filters: int = 64,
        dropout_rate: float = 0.1,
        batch_norm: bool = True
    ):
        self.input_size = input_size
        self.num_classes = num_classes
        self.filters = filters
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm
        self.model = None
    
    def conv_block(
        self,
        inputs: tf.Tensor,
        filters: int,
        kernel_size: int = 3,
        padding: str = 'same',
        activation: str = 'relu'
    ) -> tf.Tensor:
        x = layers.Conv2D(filters, kernel_size, padding=padding)(inputs)
        if self.batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation(activation)(x)
        
        x = layers.Conv2D(filters, kernel_size, padding=padding)(x)
        if self.batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation(activation)(x)
        
        return x
    
    def encoder_block(
        self,
        inputs: tf.Tensor,
        filters: int
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        conv = self.conv_block(inputs, filters)
        pool = layers.MaxPooling2D(pool_size=(2, 2))(conv)
        if self.dropout_rate > 0:
            pool = layers.Dropout(self.dropout_rate)(pool)
        return conv, pool
    
    def decoder_block(
        self,
        inputs: tf.Tensor,
        skip_features: tf.Tensor,
        filters: int
    ) -> tf.Tensor:
        x = layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding='same')(inputs)
        x = layers.Concatenate()([x, skip_features])
        if self.dropout_rate > 0:
            x = layers.Dropout(self.dropout_rate)(x)
        x = self.conv_block(x, filters)
        return x
    
    def build(self) -> models.Model:
        inputs = layers.Input(self.input_size)
        
        c1, p1 = self.encoder_block(inputs, self.filters)
        c2, p2 = self.encoder_block(p1, self.filters * 2)
        c3, p3 = self.encoder_block(p2, self.filters * 4)
        c4, p4 = self.encoder_block(p3, self.filters * 8)
        
        bn = self.conv_block(p4, self.filters * 16)
        
        d1 = self.decoder_block(bn, c4, self.filters * 8)
        d2 = self.decoder_block(d1, c3, self.filters * 4)
        d3 = self.decoder_block(d2, c2, self.filters * 2)
        d4 = self.decoder_block(d3, c1, self.filters)
        
        if self.num_classes == 1:
            outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(d4)
        else:
            outputs = layers.Conv2D(self.num_classes, (1, 1), activation='softmax')(d4)
        
        self.model = models.Model(inputs=[inputs], outputs=[outputs])
        return self.model
    
    def get_model(self) -> models.Model:
        if self.model is None:
            self.build()
        return self.model
    
    def load_weights(self, weights_path: str):
        if self.model is None:
            self.build()
        self.model.load_weights(weights_path)
    
    def save_model(self, save_path: str):
        if self.model is not None:
            self.model.save(save_path)


def build_unet(
    input_size: Tuple[int, int, int] = (Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1], Config.INPUT_CHANNELS),
    num_classes: int = Config.NUM_CLASSES,
    filters: int = 64,
    dropout_rate: float = 0.1,
    batch_norm: bool = True
) -> models.Model:
    unet = UNet(
        input_size=input_size,
        num_classes=num_classes,
        filters=filters,
        dropout_rate=dropout_rate,
        batch_norm=batch_norm
    )
    return unet.build()


class UNetPlusPlus(UNet):
    def build(self) -> models.Model:
        inputs = layers.Input(self.input_size)
        
        x0_0 = self.conv_block(inputs, self.filters)
        p1 = layers.MaxPooling2D(pool_size=(2, 2))(x0_0)
        if self.dropout_rate > 0:
            p1 = layers.Dropout(self.dropout_rate)(p1)
        
        x1_0 = self.conv_block(p1, self.filters * 2)
        p2 = layers.MaxPooling2D(pool_size=(2, 2))(x1_0)
        if self.dropout_rate > 0:
            p2 = layers.Dropout(self.dropout_rate)(p2)
        
        x2_0 = self.conv_block(p2, self.filters * 4)
        p3 = layers.MaxPooling2D(pool_size=(2, 2))(x2_0)
        if self.dropout_rate > 0:
            p3 = layers.Dropout(self.dropout_rate)(p3)
        
        x3_0 = self.conv_block(p3, self.filters * 8)
        p4 = layers.MaxPooling2D(pool_size=(2, 2))(x3_0)
        if self.dropout_rate > 0:
            p4 = layers.Dropout(self.dropout_rate)(p4)
        
        x4_0 = self.conv_block(p4, self.filters * 16)
        
        up1_0 = layers.Conv2DTranspose(self.filters, (2, 2), strides=(2, 2), padding='same')(x1_0)
        x0_1 = layers.Concatenate()([x0_0, up1_0])
        x0_1 = self.conv_block(x0_1, self.filters)
        
        up2_0 = layers.Conv2DTranspose(self.filters * 2, (2, 2), strides=(2, 2), padding='same')(x2_0)
        x1_1 = layers.Concatenate()([x1_0, up2_0])
        x1_1 = self.conv_block(x1_1, self.filters * 2)
        
        up3_0 = layers.Conv2DTranspose(self.filters * 4, (2, 2), strides=(2, 2), padding='same')(x3_0)
        x2_1 = layers.Concatenate()([x2_0, up3_0])
        x2_1 = self.conv_block(x2_1, self.filters * 4)
        
        up4_0 = layers.Conv2DTranspose(self.filters * 8, (2, 2), strides=(2, 2), padding='same')(x4_0)
        x3_1 = layers.Concatenate()([x3_0, up4_0])
        x3_1 = self.conv_block(x3_1, self.filters * 8)
        
        up1_1 = layers.Conv2DTranspose(self.filters, (2, 2), strides=(2, 2), padding='same')(x1_1)
        x0_2 = layers.Concatenate()([x0_0, x0_1, up1_1])
        x0_2 = self.conv_block(x0_2, self.filters)
        
        up2_1 = layers.Conv2DTranspose(self.filters * 2, (2, 2), strides=(2, 2), padding='same')(x2_1)
        x1_2 = layers.Concatenate()([x1_0, x1_1, up2_1])
        x1_2 = self.conv_block(x1_2, self.filters * 2)
        
        up3_1 = layers.Conv2DTranspose(self.filters * 4, (2, 2), strides=(2, 2), padding='same')(x3_1)
        x2_2 = layers.Concatenate()([x2_0, x2_1, up3_1])
        x2_2 = self.conv_block(x2_2, self.filters * 4)
        
        up1_2 = layers.Conv2DTranspose(self.filters, (2, 2), strides=(2, 2), padding='same')(x1_2)
        x0_3 = layers.Concatenate()([x0_0, x0_1, x0_2, up1_2])
        x0_3 = self.conv_block(x0_3, self.filters)
        
        up2_2 = layers.Conv2DTranspose(self.filters * 2, (2, 2), strides=(2, 2), padding='same')(x2_2)
        x1_3 = layers.Concatenate()([x1_0, x1_1, x1_2, up2_2])
        x1_3 = self.conv_block(x1_3, self.filters * 2)
        
        up1_3 = layers.Conv2DTranspose(self.filters, (2, 2), strides=(2, 2), padding='same')(x1_3)
        x0_4 = layers.Concatenate()([x0_0, x0_1, x0_2, x0_3, up1_3])
        x0_4 = self.conv_block(x0_4, self.filters)
        
        if self.num_classes == 1:
            output1 = layers.Conv2D(1, (1, 1), activation='sigmoid', name='output1')(x0_1)
            output2 = layers.Conv2D(1, (1, 1), activation='sigmoid', name='output2')(x0_2)
            output3 = layers.Conv2D(1, (1, 1), activation='sigmoid', name='output3')(x0_3)
            output4 = layers.Conv2D(1, (1, 1), activation='sigmoid', name='output4')(x0_4)
        else:
            output1 = layers.Conv2D(self.num_classes, (1, 1), activation='softmax', name='output1')(x0_1)
            output2 = layers.Conv2D(self.num_classes, (1, 1), activation='softmax', name='output2')(x0_2)
            output3 = layers.Conv2D(self.num_classes, (1, 1), activation='softmax', name='output3')(x0_3)
            output4 = layers.Conv2D(self.num_classes, (1, 1), activation='softmax', name='output4')(x0_4)
        
        self.model = models.Model(
            inputs=[inputs],
            outputs=[output1, output2, output3, output4]
        )
        return self.model


def build_unet_plus_plus(
    input_size: Tuple[int, int, int] = (Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1], Config.INPUT_CHANNELS),
    num_classes: int = Config.NUM_CLASSES,
    filters: int = 64,
    dropout_rate: float = 0.1,
    batch_norm: bool = True
) -> models.Model:
    unet_pp = UNetPlusPlus(
        input_size=input_size,
        num_classes=num_classes,
        filters=filters,
        dropout_rate=dropout_rate,
        batch_norm=batch_norm
    )
    return unet_pp.build()
