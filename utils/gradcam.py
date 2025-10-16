import tensorflow as tf
import numpy as np
import cv2
from config import *

class GradCAM:
    """Generate Grad-CAM heatmaps for model predictions"""
    
    def __init__(self, model, layer_name=None):
        self.model = model
        self.layer_name = layer_name or self.find_target_layer()
        
    def find_target_layer(self):
        """Find the last convolutional layer"""
        for layer in reversed(self.model.layers):
            # Check if layer has 4D output (conv layer)
            if len(layer.output.shape) == 4:
                return layer.name
        raise ValueError("Could not find 4D layer. Cannot apply GradCAM.")
    
    def generate_heatmap(self, img_array, pred_index=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            img_array: Preprocessed image array (1, H, W, 3)
            pred_index: Class index (None for binary classification)
        
        Returns:
            heatmap: Grad-CAM heatmap (H, W)
        """
        # Create gradient model
        grad_model = tf.keras.models.Model(
            inputs=self.model.input,
            outputs=[
                self.model.get_layer(self.layer_name).output,
                self.model.output
            ]
        )
        
        # Get gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            
            # For binary classification
            if pred_index is None:
                loss = predictions[0]
            else:
                loss = predictions[:, pred_index]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Pool gradients across spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the channels by gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, img_path, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            img_path: Path to original image
            heatmap: Grad-CAM heatmap
            alpha: Transparency of heatmap overlay
            colormap: OpenCV colormap
        
        Returns:
            superimposed_img: Image with heatmap overlay
        """
        # Load original image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Superimpose heatmap on image
        superimposed_img = heatmap * alpha + img
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
        
        return superimposed_img
    
    def generate_and_overlay(self, img_path, img_array):
        """
        Complete pipeline: generate heatmap and overlay on image
        
        Args:
            img_path: Path to original image
            img_array: Preprocessed image array
        
        Returns:
            overlaid_img: Image with heatmap overlay
            heatmap: Raw heatmap
        """
        # Generate heatmap
        heatmap = self.generate_heatmap(img_array)
        
        # Overlay on image
        overlaid_img = self.overlay_heatmap(img_path, heatmap)
        
        return overlaid_img, heatmap

def test_gradcam():
    """Test Grad-CAM on a sample image"""
    from tensorflow.keras.models import load_model
    from utils.data_loader import DataLoader
    import matplotlib.pyplot as plt
    
    print("🧪 Testing Grad-CAM...")
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print("❌ Model not found. Train the model first!")
        return
    
    # Load model
    print("📥 Loading model...")
    model = load_model(MODEL_PATH)
    
    # Create Grad-CAM
    gradcam = GradCAM(model)
    print(f"✅ Using layer: {gradcam.layer_name}")
    
    # Load a test image
    test_img_path = "data/test/FAKE"  # Adjust path
    import glob
    test_images = glob.glob(os.path.join(test_img_path, "*.jpg"))[:1]
    
    if not test_images:
        print("❌ No test images found!")
        return
    
    img_path = test_images[0]
    print(f"📷 Testing on: {img_path}")
    
    # Preprocess
    loader = DataLoader()
    img_array = loader.preprocess_single_image(img_path)
    
    # Generate prediction
    prediction = model.predict(img_array, verbose=0)[0][0]
    print(f"🎯 Prediction: {prediction:.4f} ({'Fake' if prediction > 0.5 else 'Real'})")
    
    # Generate heatmap
    overlaid_img, heatmap = gradcam.generate_and_overlay(img_path, img_array)
    
    # Display
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    orig_img = cv2.imread(img_path)
    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    axes[0].imshow(orig_img)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(overlaid_img)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('gradcam_test.png')
    print("✅ Grad-CAM test saved to gradcam_test.png")
    plt.close()

if __name__ == "__main__":
    test_gradcam()