import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import DataLoader
from utils.model_builder import AIDetectorModel
from config import *
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import json

class Trainer:
    """Main training pipeline"""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.model_builder = AIDetectorModel(model_name=MODEL_NAME)
        self.history = None
        
    def setup(self):
        """Setup data and model"""
        print("🔧 Setting up training pipeline...")
        
        # Create directories
        create_directories()
        
        # Load data
        print("\n📊 Loading data...")
        self.train_gen, self.val_gen, self.test_gen = self.data_loader.create_data_generators()
        
        # Build model
        print("\n🧠 Building model...")
        self.model = self.model_builder.build_model()
        self.model_builder.compile_model()
        self.model_builder.get_model_summary()
        
        print("✅ Setup complete!\n")
    
    def get_callbacks(self):
        """Create training callbacks"""
        callbacks = [
            # Save best model
            ModelCheckpoint(
                MODEL_PATH,
                monitor='val_loss',
                save_best_only=True,
                mode='min',
                verbose=1
            ),
            
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self):
        """Train the model"""
        print("🚀 Starting training...\n")
        
        self.history = self.model.fit(
            self.train_gen,
            validation_data=self.val_gen,
            epochs=EPOCHS,
            callbacks=self.get_callbacks(),
            verbose=1
        )
        
        print("\n✅ Training complete!")
        return self.history
    
    def evaluate(self):
        """Evaluate on test set"""
        print("\n📊 Evaluating on test set...")
        
        results = self.model.evaluate(self.test_gen, verbose=1)
        
        print("\n" + "="*50)
        print("TEST SET RESULTS")
        print("="*50)
        metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
        for metric, value in zip(metrics, results):
            print(f"{metric.capitalize()}: {value:.4f}")
        print("="*50 + "\n")
        
        return results
    
    def plot_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Val')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Val')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Val')
        axes[1, 0].set_title('Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Val')
        axes[1, 1].set_title('Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'))
        print(f"📊 Training plots saved to {MODEL_DIR}/training_history.png")
        plt.close()
    
    def save_history(self):
        """Save training history"""
        if self.history is None:
            return
        
        history_path = os.path.join(MODEL_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history.history, f, indent=2)
        print(f"💾 Training history saved to {history_path}")

def main():
    print("="*60)
    print("🤖 AI IMAGE DETECTOR - TRAINING")
    print("="*60 + "\n")
    
    # Initialize trainer
    trainer = Trainer()
    
    # Setup
    trainer.setup()
    
    # Train
    trainer.train()
    
    # Evaluate
    trainer.evaluate()
    
    # Save plots and history
    trainer.plot_history()
    trainer.save_history()
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"📁 Model saved to: {MODEL_PATH}")
    print(f"📊 Plots saved to: {MODEL_DIR}/training_history.png")
    print("\n🚀 Next step: Run 'python app.py' to start the web interface")

if __name__ == "__main__":
    main()