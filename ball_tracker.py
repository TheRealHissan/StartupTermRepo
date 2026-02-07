"""
Sports Ball Real-Time Tracker
Detects and tracks soccer balls using YOLOv8
Supports both webcam and phone IP camera streaming
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BallTracker:
    """Real-time ball tracker with bounding box visualization."""
    
    def __init__(self, model_name="yolov8n.pt", confidence_threshold=0.1, nms_threshold=0.4):
        """
        Initialize ball tracker.
        
        Args:
            model_name: YOLO model to use (yolov8n=fastest, yolov8s=more accurate)
            confidence_threshold: Minimum confidence for detections (0.1 = 10%)
            nms_threshold: Non-Maximum Suppression threshold (lower = fewer overlapping detections)
        """
        logger.info(f"Loading YOLO model: {model_name}...")
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.tracked_balls = {}  # Track ball positions over time
        self.next_ball_id = 0
        self.frame_count = 0
        self.ball_trail = deque(maxlen=40)  # Trail buffer - stores last 40 positions
        
        logger.info(f"✓ Model loaded (NMS threshold: {nms_threshold})")
    
    def enhance_frame(self, frame):
        """
        Enhance frame to improve ball visibility.
        Adaptive preprocessing - gentler with extreme lighting.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Check image brightness to decide enhancement strength
        avg_brightness = np.mean(l)
        
        if avg_brightness < 60:
            # Very dim lighting - use gentler enhancement
            logger.debug(f"Very dim image (brightness: {avg_brightness:.0f}) - using gentle enhancement")
            clipLimit = 2.0
            alpha_sharpen = 1.1  # Very light sharpening
        elif avg_brightness > 200:
            # Very bright lighting - gentle enhancement
            logger.debug(f"Very bright image (brightness: {avg_brightness:.0f}) - using gentle enhancement")
            clipLimit = 2.0
            alpha_sharpen = 1.1
        else:
            # Normal lighting - standard enhancement
            clipLimit = 3.0
            alpha_sharpen = 1.2
        
        # Apply CLAHE with adaptive settings
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Merge back
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        frame = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # Light unsharp mask only for normal-lit images
        if 60 < avg_brightness < 200:
            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            frame = cv2.addWeighted(frame, alpha_sharpen, blurred, -(alpha_sharpen - 1.0), 0)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        
        return frame
    
    def detect_balls(self, frame):
        """
        Detect sports balls in frame.
        Accepts YOLO class 32 (sports ball from COCO) or class 0 (from fine-tuned models).
        
        Returns:
            List of detections with (x1, y1, x2, y2, confidence, class_id)
        """
        # Run YOLO inference with NMS threshold
        results = self.model(frame, conf=self.confidence_threshold, iou=self.nms_threshold, verbose=False)
        
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                # Accept class 32 (COCO sports ball) OR class 0 (fine-tuned model)
                if cls_id not in [0, 32]:
                    continue
                
                # Also require decent confidence for sports balls
                if conf < 0.40:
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
    
    def track_frame(self, frame):
        """
        Process frame: detect balls and draw circular outlines with trail.
        
        Returns:
            Frame with drawn detections, list of detections
        """
        self.frame_count += 1
        
        # Enhance frame to improve visibility
        frame = self.enhance_frame(frame)
        
        # Detect balls
        detections = self.detect_balls(frame)
        
        # Draw detections on frame
        display_frame = frame.copy()
        
        # Draw trail first (behind the current ball)
        self._draw_trail(display_frame)
        
        for det in detections:
            x1, y1 = int(det['x1']), int(det['y1'])
            x2, y2 = int(det['x2']), int(det['y2'])
            conf = det['confidence']
            cx, cy = int(det['cx']), int(det['cy'])
            
            # Calculate ball radius from bbox
            radius = int(max(x2 - x1, y2 - y1) / 2)
            
            # Green circle outline (thicker - 5px wide)
            cv2.circle(display_frame, (cx, cy), radius, (0, 255, 0), 5)
            
            # White inner circle outline
            cv2.circle(display_frame, (cx, cy), radius - 2, (255, 255, 255), 2)
            
            # Confidence label
            label = f"Ball {conf:.2f}"
            cv2.putText(display_frame, label, (cx - 30, cy - radius - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Center point (small red dot)
            cv2.circle(display_frame, (cx, cy), 2, (0, 0, 255), -1)
            
            # Add current position to trail
            self.ball_trail.append((cx, cy))
        
        # Info text
        cv2.putText(display_frame, f"Detections: {len(detections)} | Frame: {self.frame_count} | Conf Thresh: {self.confidence_threshold}", 
                   (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "Press Q to quit", 
                   (5, display_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return display_frame, detections
    
    def _draw_trail(self, frame):
        """Draw the fading bright red trail of the ball."""
        if len(self.ball_trail) < 2:
            return
        
        # Draw trail with fading effect
        trail_list = list(self.ball_trail)
        
        for i in range(len(trail_list) - 1):
            # Calculate alpha (opacity) - older points more transparent
            alpha = (i + 1) / len(trail_list)
            
            pt1 = (int(trail_list[i][0]), int(trail_list[i][1]))
            pt2 = (int(trail_list[i + 1][0]), int(trail_list[i + 1][1]))
            
            # Bright red color (BGR: blue=0, green=0, red=255*alpha)
            red_value = int(255 * alpha)
            color = (0, 0, red_value)
            thickness = max(2, int(8 * alpha))  # Thicker line (was 4, now 8)
            
            cv2.line(frame, pt1, pt2, color, thickness)
            
            # Draw circles at each trail point for better visibility
            radius = max(3, int(8 * alpha))  # Bigger circles (was 5, now 8)
            cv2.circle(frame, pt2, radius, color, -1)
    
    def run_webcam(self):
        """Run real-time tracking on webcam."""
        logger.info("Starting webcam tracker... Press Q to quit")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # AGGRESSIVE: Disable ALL autofocus - focus on ball, not face
        logger.info("Disabling autofocus and enabling manual exposure...")
        try:
            # Disable autofocus completely
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            
            # Try to set manual focus (may not work on all cameras)
            try:
                cap.set(cv2.CAP_PROP_FOCUS_ABSOLUTE, 0)
            except:
                pass
            
            # Manual exposure control - THIS IS THE KEY FIX
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)  # Turn OFF auto-exposure
            cap.set(cv2.CAP_PROP_EXPOSURE, -3)       # Manual exposure (brighter)
            
            # Brightness and contrast
            cap.set(cv2.CAP_PROP_BRIGHTNESS, 80)
            cap.set(cv2.CAP_PROP_CONTRAST, 60)
            cap.set(cv2.CAP_PROP_SATURATION, 90)
            
            logger.info("✓ Camera optimized for ball tracking (autofocus DISABLED)")
        except Exception as e:
            logger.warning(f"Some camera settings unavailable: {e}")
        
        if not cap.isOpened():
            logger.error("Cannot open webcam!")
            return
        
        detection_count = 0
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Track balls
                display_frame, detections = self.track_frame(frame)
                detection_count += len(detections)
                
                # Show frame
                cv2.imshow("Sports Ball Tracker", display_frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            # Print stats
            print(f"\n{'='*50}")
            print(f"Tracking Complete")
            print(f"  Total frames: {frame_count}")
            print(f"  Total detections: {detection_count}")
            if frame_count > 0:
                print(f"  Avg detections/frame: {detection_count/frame_count:.2f}")
            print(f"{'='*50}\n")
    
    def run_ip_camera(self, ip_address):
        """Run real-time tracking on IP camera stream (e.g., phone)."""
        logger.info(f"Starting IP camera tracker from {ip_address}... Press Q to quit")
        logger.info("Optimizing for IP camera (reducing resolution for faster FPS)...")
        
        # Try multiple URL formats - DroidCam first (uses port 4747)
        urls_to_try = [
            # DroidCam ports
            f"http://{ip_address}:4747/video",
            f"http://{ip_address}:4747/",
            
            # IP Webcam
            f"http://{ip_address}:8080/video",
            f"http://{ip_address}:8080/",
            f"http://{ip_address}:8081/video",
            
            # RTSP (less common but try it)
            f"rtsp://{ip_address}:8554/iriun",
            f"rtsp://{ip_address}:554/stream",
        ]
        
        cap = None
        connected_url = None
        
        for url in urls_to_try:
            logger.info(f"Trying {url}...")
            try:
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    # Test if we can actually read a frame
                    ret, frame = cap.read()
                    if ret:
                        logger.info(f"✓ Connected to {url}")
                        connected_url = url
                        break
                    else:
                        cap.release()
                        cap = None
            except Exception as e:
                logger.debug(f"  Failed: {e}")
                continue
        
        if not cap or not cap.isOpened():
            logger.error(f"\n✗ Cannot connect to {ip_address}")
            logger.error(f"\nTroubleshooting for DroidCam:")
            logger.error(f"1. On your phone, open DroidCam app")
            logger.error(f"2. Check the IP address shown (should be 192.168.x.x)")
            logger.error(f"3. Make sure 'Start' button is tapped (green indicator)")
            logger.error(f"4. Phone and PC must be on SAME WiFi network")
            logger.error(f"5. Try: python ball_tracker.py --phone {ip_address}")
            logger.error(f"\nIf still not working:")
            logger.error(f"- Restart DroidCam app on phone")
            logger.error(f"- Check PC firewall allows connections")
            logger.error(f"- Try connecting from phone browser: http://{ip_address}:4747")
            return
        
        logger.info("✓ Connected to IP camera!")
        
        detection_count = 0
        frame_count = 0
        frame_skip = 0  # Skip every other frame to reduce jitter
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Lost connection to IP camera")
                    break
                
                frame_count += 1
                
                # Skip every 2nd frame for IP cameras (improves perceived smoothness)
                frame_skip += 1
                if frame_skip < 2:
                    continue
                frame_skip = 0
                
                # Reduce resolution for faster processing (IP cameras are often slow)
                # 640x480 instead of 1280x720 for 4x faster processing
                frame = cv2.resize(frame, (640, 480))
                
                # Track balls
                display_frame, detections = self.track_frame(frame)
                detection_count += len(detections)
                
                # Show frame
                cv2.imshow("Sports Ball Tracker (IP Camera)", display_frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    break
        
        except KeyboardInterrupt:
            logger.info("Stopped by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            # Print stats
            print(f"\n{'='*50}")
            print(f"Tracking Complete")
            print(f"  Total frames: {frame_count}")
            print(f"  Total detections: {detection_count}")
            if frame_count > 0:
                print(f"  Avg detections/frame: {detection_count/frame_count:.2f}")
            print(f"{'='*50}\n")


if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════╗
║      Sports Ball Real-Time Tracker                    ║
╚════════════════════════════════════════════════════════╝

Usage:
  python ball_tracker.py                (Use webcam)
  python ball_tracker.py --phone 192.168.1.100  (Use phone camera)

TO USE DROIDCAM:
  1. Open DroidCam app on your phone
  2. Tap the "Start" button (will show green indicator)
  3. Note the IP address shown (e.g., 192.168.1.100)
  4. Run: python ball_tracker.py --phone 192.168.1.100

FOR OTHER APPS:
  1. Open streaming app on phone
  2. Note the IP address shown
  3. Run: python ball_tracker.py --phone 192.168.1.100

IMPORTANT:
- Phone and PC must be on SAME WiFi network
- Keep good lighting for ball detection
- Hold phone steady and pointed at the ball
    """)
    
    # Parse arguments
    model = "yolov8n.pt"
    phone_ip = None
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--phone":
            if i + 1 < len(sys.argv):
                phone_ip = sys.argv[i + 1]
                i += 2
            else:
                logger.error("Missing phone IP address")
                logger.error("Usage: python ball_tracker.py --phone 192.168.1.100 [--model yolov8s.pt]")
                sys.exit(1)
        elif sys.argv[i] == "--model":
            if i + 1 < len(sys.argv):
                model = sys.argv[i + 1]
                i += 2
            else:
                logger.error("Missing model name")
                sys.exit(1)
        else:
            i += 1
    
    # Create tracker with selected model
    tracker = BallTracker(model_name=model)
    
    # Run with phone or webcam
    if phone_ip:
        tracker.run_ip_camera(phone_ip)
    else:
        tracker.run_webcam()
