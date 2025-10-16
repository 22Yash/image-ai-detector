import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import cv2
from config import *

class DataLoader:
    """Handles data loading and preprocessing for AI image detection"""
    
    def __init__(self):
        self.img_size = IMG_SIZE
        self.batch_size = BATCH_SIZE
        
    def create_data_generators(self):
        """Create training and validation data generators with augmentation"""
        
        # Training data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=AUGMENTATION_CONFIG['rotation_range'],
            width_shift_range=AUGMENTATION_CONFIG['width_shift_range'],
            height_shift_range=AUGMENTATION_CONFIG['height_shift_range'],
            horizontal_flip=AUGMENTATION_CONFIG['horizontal_flip'],
            zoom_range=AUGMENTATION_CONFIG['zoom_range'],
            brightness_range=AUGMENTATION_CONFIG['brightness_range'],
            validation_split=VALIDATION_SPLIT,
            fill_mode='nearest'
        )
        
        # Test data (no augmentation)
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='training',
            shuffle=True,
            seed=42
        )
        
        # Validation generator
        val_generator = train_datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation',
            shuffle=False,
            seed=42
        )
        
        # Test generator
        test_generator = test_datagen.flow_from_directory(
            TEST_DIR,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def preprocess_single_image(self, image_path):
        """Preprocess a single uploaded image for prediction"""
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize
            img = cv2.resize(img, self.img_size)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
        
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def get_dataset_info(self, generator):
        """Get information about the dataset"""
        info = {
            'num_samples': generator.samples,
            'num_classes': generator.num_classes,
            'class_indices': generator.class_indices,
            'batch_size': generator.batch_size,
            'image_shape': generator.image_shape
        }
        return info
    
    def display_sample_batch(self, generator):
        """Display information about a sample batch"""
        images, labels = next(generator)
        
        print("\n📸 Sample Batch Info:")
        print(f"  Batch shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
        print(f"  Label distribution: Real={np.sum(labels==0)}, Fake={np.sum(labels==1)}")
        
        return images, labels

def test_data_loader():
    """Test the data loader"""
    print("🧪 Testing Data Loader...")
    
    loader = DataLoader()
    
    try:
        train_gen, val_gen, test_gen = loader.create_data_generators()
        
        print("\n✅ Data generators created successfully!")
        
        # Display info
        print("\n📊 Training Data:")
        train_info = loader.get_dataset_info(train_gen)
        for key, value in train_info.items():
            print(f"  {key}: {value}")
        
        print("\n📊 Validation Data:")
        val_info = loader.get_dataset_info(val_gen)
        print(f"  num_samples: {val_info['num_samples']}")
        
        print("\n📊 Test Data:")
        test_info = loader.get_dataset_info(test_gen)
        print(f"  num_samples: {test_info['num_samples']}")
        
        # Display sample batch
        loader.display_sample_batch(train_gen)
        
        print("\n✅ Data loader test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False

if __name__ == "__main__":
    test_data_loader()