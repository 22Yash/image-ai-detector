import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, EfficientNetB0, MobileNetV2
from tensorflow.keras.optimizers import Adam
from config import *

class AIDetectorModel:
    """Build and compile AI image detection model"""
    
    def __init__(self, model_name='ResNet50'):
        self.model_name = model_name
        self.img_size = IMG_SIZE
        self.model = None
        
    def build_model(self):
        """Build the model architecture"""
        
        # Input layer
        inputs = layers.Input(shape=(*self.img_size, 3))
        
        # Load pretrained base model
        if self.model_name == 'ResNet50':
            base_model = ResNet50(
                include_top=False,
                weights='imagenet' if USE_PRETRAINED else None,
                input_tensor=inputs,
                pooling=None
            )
            
        elif self.model_name == 'EfficientNetB0':
            base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet' if USE_PRETRAINED else None,
                input_tensor=inputs,
                pooling=None
            )
            
        elif self.model_name == 'MobileNetV2':
            base_model = MobileNetV2(
                include_top=False,
                weights='imagenet' if USE_PRETRAINED else None,
                input_tensor=inputs,
                pooling=None
            )
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Freeze base model layers if specified
        if FREEZE_BASE:
            base_model.trainable = False
            print(f"🔒 Frozen base model layers")
        
        # Build top layers
        x = base_model.output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        print(f"✅ Built {self.model_name} model")
        return self.model
    
    def compile_model(self):
        """Compile the model"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        print("✅ Model compiled")
        return self.model
    
    def get_model_summary(self):
        """Print model summary"""
        if self.model is None:
            raise ValueError("Model not built yet.")
        
        print("\n" + "="*60)
        print(f"MODEL ARCHITECTURE: {self.model_name}")
        print("="*60)
        self.model.summary()
        
        # Count parameters
        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        non_trainable_params = sum([tf.size(w).numpy() for w in self.model.non_trainable_weights])
        
        print("\n" + "="*60)
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {non_trainable_params:,}")
        print(f"Total parameters: {trainable_params + non_trainable_params:,}")
        print("="*60 + "\n")
    
    def unfreeze_base_model(self, num_layers=None):
        """Unfreeze base model layers for fine-tuning"""
        if self.model is None:
            raise ValueError("Model not built yet.")
        
        # Get base model (first layer of the full model)
        base_model = self.model.layers[1]
        base_model.trainable = True
        
        # Optionally freeze early layers
        if num_layers:
            for layer in base_model.layers[:-num_layers]:
                layer.trainable = False
            print(f"🔓 Unfroze last {num_layers} layers of base model")
        else:
            print("🔓 Unfroze all base model layers")
        
        # Recompile with lower learning rate for fine-tuning
        self.model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE/10),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        return self.model

def test_model_builder():
    """Test model builder"""
    print("🧪 Testing Model Builder...")
    
    builder = AIDetectorModel(model_name=MODEL_NAME)
    
    # Build model
    model = builder.build_model()
    builder.compile_model()
    
    # Show summary
    builder.get_model_summary()
    
    # Test prediction shape
    import numpy as np
    dummy_input = np.random.rand(1, *IMG_SIZE, 3).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    
    print(f"✅ Test prediction shape: {output.shape}")
    print(f"✅ Test prediction value: {output[0][0]:.4f}")
    print("\n✅ Model builder test passed!")

if __name__ == "__main__":
    test_model_builder()