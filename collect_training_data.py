"""
Collect training data by auto-saving high-confidence ball detections.
Used for pseudo-labeling without manual annotation.

Usage:
  python collect_training_data.py --phone 10.4.5.254 [--confidence 0.75]
  python collect_training_data.py [--confidence 0.75]  # Uses webcam
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import logging
import sys
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingDataCollector:
    """Collect high-confidence ball detections for training."""
    
    def __init__(self, model_name="yolov8s.pt", confidence_threshold=0.1, save_confidence=0.75):
        """
        Initialize collector.
        
        Args:
            model_name: YOLO model to use
            confidence_threshold: Minimum confidence for any detection
            save_confidence: Confidence threshold for SAVING frames (for training)
        """
        logger.info(f"Loading YOLO model: {model_name}...")
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.save_confidence = save_confidence
        self.nms_threshold = 0.4
        
        # Create training data directory
        self.train_dir = "training_data"
        self.images_dir = os.path.join(self.train_dir, "images")
        self.labels_dir = os.path.join(self.train_dir, "labels")
        
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)
        
        self.frame_count = 0
        self.saved_frames = 0
        self.detections_count = 0
        
        logger.info(f"✓ Model loaded")
        logger.info(f"Will save frames with confidence > {save_confidence}")
        logger.info(f"Saving to: {self.images_dir}/")
    
    def enhance_frame(self, frame):
        """Enhance frame for better detection."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        avg_brightness = np.mean(l)
        
        if avg_brightness < 60 or avg_brightness > 200:
            clipLimit = 2.0
            alpha_sharpen = 1.1
        else:
            clipLimit = 3.0
            alpha_sharpen = 1.2
        
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        frame = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        if 60 < avg_brightness < 200:
            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            frame = cv2.addWeighted(frame, alpha_sharpen, blurred, -(alpha_sharpen - 1.0), 0)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        
        return frame
    
    def detect_balls(self, frame):
        """Detect sports balls (YOLO class 32)."""
        results = self.model(frame, conf=self.confidence_threshold, iou=self.nms_threshold, verbose=False)
        
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                # Only class 32 (sports ball)
                if cls_id != 32:
                    continue
                
                if conf < 0.2:
                    continue
                
                detections.append({
                    'x1': float(x1),
                    'y1': float(y1),
                    'x2': float(x2),
                    'y2': float(y2),
                    'confidence': conf,
                    'class_id': cls_id,
                    'cx': (float(x1) + float(x2)) / 2,
                    'cy': (float(y1) + float(y2)) / 2
                })
        
        return detections
    
    def save_training_sample(self, frame, detections):
        """Save frame and YOLO format annotations if confidence is high enough."""
        # Check if any detection is high confidence
        high_conf_detections = [d for d in detections if d['confidence'] >= self.save_confidence]
        
        if not high_conf_detections:
            return False
        
        # Save image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        img_name = f"ball_{self.saved_frames:04d}_{timestamp}.jpg"
        img_path = os.path.join(self.images_dir, img_name)
        cv2.imwrite(img_path, frame)
        
        # Save YOLO format labels
        h, w = frame.shape[:2]
        label_name = img_name.replace('.jpg', '.txt')
        label_path = os.path.join(self.labels_dir, label_name)
        
        with open(label_path, 'w') as f:
            for det in high_conf_detections:
                # YOLO format: class_id center_x_norm center_y_norm width_norm height_norm
                cx_norm = det['cx'] / w
                cy_norm = det['cy'] / h
                width_norm = (det['x2'] - det['x1']) / w
                height_norm = (det['y2'] - det['y1']) / h
                
                # Class 32 -> relabel as class 0 (ball)
                f.write(f"0 {cx_norm:.6f} {cy_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
        
        self.saved_frames += 1
        confidence_avg = np.mean([d['confidence'] for d in high_conf_detections])
        logger.info(f"  ✓ Saved {self.saved_frames:3d}: {img_name} (avg conf: {confidence_avg:.3f})")
        
        return True
    
    def process_frame(self, frame):
        """Process single frame."""
        self.frame_count += 1
        
        # Enhance and detect
        frame_enhanced = self.enhance_frame(frame)
        detections = self.detect_balls(frame_enhanced)
        self.detections_count += len(detections)
        
        # Try to save if high confidence
        if detections:
            self.save_training_sample(frame, detections)
        
        # Draw detections for preview
        display_frame = frame_enhanced.copy()
        for det in detections:
            x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
            conf = det['confidence']
            
            # Green for normal, bright green for high confidence
            if conf >= self.save_confidence:
                color = (0, 255, 0)
                thickness = 3
            else:
                color = (0, 165, 255)
                thickness = 1
            
            cv2.circle(display_frame, ((x1+x2)//2, (y1+y2)//2), 
                      max(x2-x1, y2-y1)//2, color, thickness)
            cv2.putText(display_frame, f"{conf:.2f}", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Show info
        info_text = f"Frames: {self.frame_count} | Detections: {self.detections_count} | Saved: {self.saved_frames}"
        cv2.putText(display_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "Green=Save this (conf>=0.75), Orange=Low conf, Q=Quit",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return display_frame
    
    def run_ip_camera(self, ip_address):
        """Stream from IP camera."""
        logger.info(f"Connecting to {ip_address}...")
        
        urls_to_try = [
            f"http://{ip_address}:4747/video",
            f"http://{ip_address}:4747/",
            f"http://{ip_address}:8080/video",
            f"http://{ip_address}:8080/",
        ]
        
        cap = None
        for url in urls_to_try:
            try:
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret:
                        logger.info(f"✓ Connected to {url}")
                        break
                    else:
                        cap.release()
                        cap = None
            except:
                continue
        
        if not cap or not cap.isOpened():
            logger.error(f"Cannot connect to {ip_address}")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Reduce resolution for speed
                frame = cv2.resize(frame, (640, 480))
                
                # Process and display
                display = self.process_frame(frame)
                cv2.imshow("Data Collection (High conf = GREEN)", display)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.print_summary()
    
    def run_webcam(self):
        """Stream from webcam."""
        logger.info("Opening webcam...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            logger.error("Cannot open webcam")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                display = self.process_frame(frame)
                cv2.imshow("Data Collection (High conf = GREEN)", display)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.print_summary()
    
    def print_summary(self):
        """Print collection summary."""
        print(f"\n{'='*60}")
        print(f"Training Data Collection Complete!")
        print(f"{'='*60}")
        print(f"  Total frames processed: {self.frame_count}")
        print(f"  Total detections: {self.detections_count}")
        print(f"  Frames saved (confidence > {self.save_confidence}): {self.saved_frames}")
        print(f"  Save location: {os.path.abspath(self.images_dir)}")
        print(f"\nNext step: python finetune_model.py")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════╗
║          Training Data Collector                       ║
║     Pseudo-Labeling for Soccer Ball Detection          ║
╚════════════════════════════════════════════════════════╝
""")
    
    # Parse arguments
    model = "yolov8s.pt"
    phone_ip = None
    save_conf = 0.75
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--phone":
            if i + 1 < len(sys.argv):
                phone_ip = sys.argv[i + 1]
                i += 2
            else:
                logger.error("Missing phone IP")
                sys.exit(1)
        elif sys.argv[i] == "--model":
            if i + 1 < len(sys.argv):
                model = sys.argv[i + 1]
                i += 2
            else:
                sys.exit(1)
        elif sys.argv[i] == "--confidence":
            if i + 1 < len(sys.argv):
                save_conf = float(sys.argv[i + 1])
                i += 2
            else:
                sys.exit(1)
        else:
            i += 1
    
    collector = TrainingDataCollector(model_name=model, save_confidence=save_conf)
    
    if phone_ip:
        collector.run_ip_camera(phone_ip)
    else:
        collector.run_webcam()
