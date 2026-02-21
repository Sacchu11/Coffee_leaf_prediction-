import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def load_data(data_dir, img_size=(150, 150), batch_size=32):
    """Loads and preprocesses the dataset with augmentation and splitting."""
    
    # Data augmentation to reduce overfitting
    train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.3
)
 # 70-30 train-validation split
    
    
    # Training data
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    
    # Validation data (only rescaling, no augmentation)
    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.3)
    
    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, val_generator

if __name__ == "__main__":
    data_dir = "dataset"
    train_gen, val_gen = load_data(data_dir)
    print("Train and validation data loaded successfully.")
