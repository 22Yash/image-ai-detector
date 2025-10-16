import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')

# Dataset paths
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# Model parameters
IMG_SIZE = (128, 128)  # ResNet50 input size
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001

# Model architecture
MODEL_NAME = 'MobileNetV2'  # Options: ResNet50, EfficientNetB0, MobileNetV2
USE_PRETRAINED = True
FREEZE_BASE = True  # Freeze base layers initially

# Training config
VALIDATION_SPLIT = 0.2
CLASS_NAMES = ['real', 'fake']
NUM_CLASSES = 2

# Data augmentation
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'horizontal_flip': True,
    'zoom_range': 0.2,
    'brightness_range': [0.8, 1.2]
}

# Grad-CAM config
GRADCAM_LAYER = 'conv5_block3_out'  # Last conv layer for ResNet50

# Flask config
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB

# Model file
MODEL_PATH = os.path.join(MODEL_DIR, 'ai_detector_model.h5')

def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = [DATA_DIR, MODEL_DIR, UPLOAD_DIR, TRAIN_DIR, TEST_DIR]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✅ All directories created!")

if __name__ == "__main__":
    create_directories()