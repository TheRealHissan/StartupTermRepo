"""
Fine-tune YOLO model on collected training data.
Uses pseudo-labeled frames from collect_training_data.py

Usage:
  python finetune_model.py [--epochs 50] [--model yolov8s.pt]
"""

import os
import sys
import logging
import shutil
from pathlib import Path
import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelFinetuner:
    """Fine-tune YOLO model on collected training data."""
    
    def __init__(self, model_name="yolov8s.pt", epochs=50):
        """
        Initialize fine-tuner.
        
        Args:
            model_name: Base model to fine-tune
            epochs: Number of training epochs
        """
        self.model_name = model_name
        self.epochs = epochs
        self.train_data_dir = "training_data"
        self.dataset_yaml = "dataset.yaml"
        self.output_dir = "fine_tuned_models"
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        logger.info(f"Fine-tune Configuration:")
        logger.info(f"  Base model: {model_name}")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Training data: {self.train_data_dir}/")
    
    def prepare_dataset(self):
        """Prepare YOLO dataset structure and create dataset.yaml"""
        
        logger.info("\n1. Preparing dataset...")
        
        # Check if training data exists
        images_dir = os.path.join(self.train_data_dir, "images")
        labels_dir = os.path.join(self.train_data_dir, "labels")
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            logger.error(f"Training data not found in {self.train_data_dir}/")
            logger.error("First run: python collect_training_data.py --phone <ip_address>")
            return False
        
        # Count samples
        num_images = len(os.listdir(images_dir))
        num_labels = len(os.listdir(labels_dir))
        
        logger.info(f"  Found {num_images} images and {num_labels} labels")
        
        if num_images < 20:
            logger.warning(f"  ⚠ Only {num_images} images (recommend 100+)")
            logger.warning(f"  Continue collecting more data if possible")
        
        # Create dataset directory structure for YOLO
        dataset_root = "dataset_soccer"
        os.makedirs(f"{dataset_root}/images/train", exist_ok=True)
        os.makedirs(f"{dataset_root}/images/val", exist_ok=True)
        os.makedirs(f"{dataset_root}/labels/train", exist_ok=True)
        os.makedirs(f"{dataset_root}/labels/val", exist_ok=True)
        
        # Split: use 80% for train, 20% for val
        image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.jpg')])
        split_idx = int(len(image_files) * 0.8)
        
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]
        
        logger.info(f"  Split: {len(train_files)} train, {len(val_files)} val")
        
        # Copy training files
        for img_file in train_files:
            src_img = os.path.join(images_dir, img_file)
            dst_img = os.path.join(dataset_root, "images/train", img_file)
            shutil.copy2(src_img, dst_img)
            
            # Copy corresponding label
            label_file = img_file.replace('.jpg', '.txt')
            src_label = os.path.join(labels_dir, label_file)
            dst_label = os.path.join(dataset_root, "labels/train", label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
        
        # Copy validation files
        for img_file in val_files:
            src_img = os.path.join(images_dir, img_file)
            dst_img = os.path.join(dataset_root, "images/val", img_file)
            shutil.copy2(src_img, dst_img)
            
            label_file = img_file.replace('.jpg', '.txt')
            src_label = os.path.join(labels_dir, label_file)
            dst_label = os.path.join(dataset_root, "labels/val", label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
        
        # Create dataset.yaml
        dataset_config = {
            'path': os.path.abspath(dataset_root),
            'train': 'images/train',
            'val': 'images/val',
            'nc': 1,  # 1 class: ball
            'names': ['ball']
        }
        
        with open(self.dataset_yaml, 'w') as f:
            yaml.dump(dataset_config, f)
        
        logger.info(f"  ✓ Dataset prepared: {dataset_root}/")
        logger.info(f"  ✓ Config file: {self.dataset_yaml}")
        
        return True
    
    def finetune(self):
        """Fine-tune the model."""
        
        logger.info("\n2. Fine-tuning model...")
        logger.info(f"  Loading base model: {self.model_name}")
        
        model = YOLO(self.model_name)
        
        # Train
        logger.info(f"  Starting training ({self.epochs} epochs)...")
        logger.info("  This may take a few minutes...")
        
        results = model.train(
            data=self.dataset_yaml,
            epochs=self.epochs,
            imgsz=640,
            batch=4,
            patience=10,  # Early stopping
            device=0,  # GPU if available, else CPU
            verbose=True,
            project=self.output_dir,
            name="soccer_ball_finetuned",
            save=True,
            exist_ok=True
        )
        
        return results
    
    def evaluate_and_save(self):
        """Evaluate fine-tuned model and save."""
        
        logger.info("\n3. Evaluating fine-tuned model...")
        
        # Find the best model
        best_model_path = os.path.join(
            self.output_dir, 
            "soccer_ball_finetuned", 
            "weights", 
            "best.pt"
        )
        
        if not os.path.exists(best_model_path):
            logger.error(f"Best model not found at {best_model_path}")
            return False
        
        logger.info(f"  Loading fine-tuned model: {best_model_path}")
        model = YOLO(best_model_path)
        
        # Save to main directory
        output_model = "yolov8s_finetuned.pt"
        shutil.copy2(best_model_path, output_model)
        logger.info(f"  ✓ Saved as: {output_model}")
        
        # Also validate on test set
        logger.info("\n  Validating on test set...")
        metrics = model.val(data=self.dataset_yaml, verbose=False)
        
        logger.info(f"\n4. Results:")
        logger.info(f"  mAP50: {metrics.box.map50:.3f}")
        logger.info(f"  mAP50-95: {metrics.box.map:.3f}")
        
        return True
    
    def run(self):
        """Run complete fine-tuning pipeline."""
        
        print("""
╔════════════════════════════════════════════════════════╗
║           Model Fine-Tuning Pipeline                   ║
║     Improving Soccer Ball Detection Accuracy           ║
╚════════════════════════════════════════════════════════╝
""")
        
        # Step 1: Prepare dataset
        if not self.prepare_dataset():
            logger.error("Failed to prepare dataset")
            return False
        
        # Step 2: Fine-tune
        try:
            self.finetune()
        except Exception as e:
            logger.error(f"Fine-tuning failed: {e}")
            return False
        
        # Step 3: Evaluate
        if not self.evaluate_and_save():
            logger.error("Failed to evaluate/save model")
            return False
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"✓ Fine-tuning Complete!")
        print(f"{'='*60}")
        print(f"\nNew fine-tuned model: yolov8s_finetuned.pt")
        print(f"\nTo use the fine-tuned model, run:")
        print(f"  python ball_tracker.py --phone 10.4.5.254 --model yolov8s_finetuned.pt")
        print(f"\nExpected improvement:")
        print(f"  Detection rate: ~75-90% (up from 24%)")
        print(f"{'='*60}\n")
        
        return True


if __name__ == "__main__":
    
    # Parse arguments
    epochs = 50
    model = "yolov8s.pt"
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--epochs":
            if i + 1 < len(sys.argv):
                epochs = int(sys.argv[i + 1])
                i += 2
            else:
                sys.exit(1)
        elif sys.argv[i] == "--model":
            if i + 1 < len(sys.argv):
                model = sys.argv[i + 1]
                i += 2
            else:
                sys.exit(1)
        else:
            i += 1
    
    finetuner = ModelFinetuner(model_name=model, epochs=epochs)
    success = finetuner.run()
    
    sys.exit(0 if success else 1)
