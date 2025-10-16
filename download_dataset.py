import os
import zipfile
import shutil
from pathlib import Path

def download_cifake_dataset():
    """Download CIFAKE dataset (Real vs AI-generated images)"""
    print("🔽 Downloading CIFAKE dataset...")
    
    # Download using Kaggle API
    os.system('kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images')
    
    print("✅ Download complete!")
    return 'cifake-real-and-ai-generated-synthetic-images.zip'

def extract_dataset(zip_file):
    """Extract and organize dataset"""
    print("📦 Extracting dataset...")
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Extract zip
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall('data')
    
    print("✅ Extraction complete!")
    
    # Remove zip file
    os.remove(zip_file)
    print("🗑️ Cleaned up zip file")

def organize_data():
    """Organize data into train/test structure"""
    print("🗂️ Organizing data structure...")
    
    # CIFAKE comes pre-organized, just verify structure
    train_real = Path('data/train/REAL')
    train_fake = Path('data/train/FAKE')
    test_real = Path('data/test/REAL')
    test_fake = Path('data/test/FAKE')
    
    if all([train_real.exists(), train_fake.exists(), test_real.exists(), test_fake.exists()]):
        # Count images
        train_real_count = len(list(train_real.glob('*.jpg'))) + len(list(train_real.glob('*.png')))
        train_fake_count = len(list(train_fake.glob('*.jpg'))) + len(list(train_fake.glob('*.png')))
        test_real_count = len(list(test_real.glob('*.jpg'))) + len(list(test_real.glob('*.png')))
        test_fake_count = len(list(test_fake.glob('*.jpg'))) + len(list(test_fake.glob('*.png')))
        
        print("\n📊 Dataset Summary:")
        print(f"  Training:")
        print(f"    - Real images: {train_real_count}")
        print(f"    - Fake images: {train_fake_count}")
        print(f"  Testing:")
        print(f"    - Real images: {test_real_count}")
        print(f"    - Fake images: {test_fake_count}")
        print(f"\n  Total: {train_real_count + train_fake_count + test_real_count + test_fake_count} images")
        return True
    else:
        print("⚠️ Warning: Expected folder structure not found!")
        print("Please check the data/ directory manually")
        return False

def main():
    print("=" * 50)
    print("🤖 AI Image Detector - Dataset Setup")
    print("=" * 50)
    
    # Check if data already exists
    if os.path.exists('data/train') and os.path.exists('data/test'):
        response = input("\n⚠️ Data folder already exists. Re-download? (y/n): ")
        if response.lower() != 'y':
            print("✅ Using existing data")
            organize_data()
            return
        else:
            shutil.rmtree('data')
            print("🗑️ Removed old data")
    
    # Download dataset
    zip_file = download_cifake_dataset()
    
    # Extract dataset
    extract_dataset(zip_file)
    
    # Organize and verify
    if organize_data():
        print("\n✅ Dataset ready for training!")
        print("📁 Location: ./data/")
        print("\n🚀 Next step: Run 'python train_model.py'")
    else:
        print("\n❌ Setup incomplete. Please check the data directory.")

if __name__ == "__main__":
    main()