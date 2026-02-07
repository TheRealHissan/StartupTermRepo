# Sports Ball Tracker

Real-time soccer ball detection and tracking using YOLOv8.

## Quick Start

### Using Webcam
```bash
python ball_tracker.py
```

### Using Phone Camera (Better Quality!)
The phone camera will give you:
- ✓ Higher image quality (less blur)
- ✓ Better auto-focus control
- ✓ Easier to position

**Setup (iOS with DroidCam):**

1. **Open DroidCam on your phone**
   - Tap the big "Start" button
   - Wait for it to turn green (streaming active)

2. **Find your phone's IP address:**
   - Look at the top/bottom of DroidCam screen
   - Shows something like `192.168.1.100` or `10.x.x.x`

3. **Run tracker on PC:**
   ```bash
   python ball_tracker.py --phone 192.168.1.100
   ```
   (Replace with your actual phone IP)

4. **Verify connection:**
   - Console should show: `Trying http://192.168.1.100:4747/video...`
   - Then: `✓ Connected!`
   - Ball detections will appear

**Setup (Android with IP Webcam):**

1. **Open IP Webcam on your phone**
   - Tap "Start server" button
   - Note the IP shown (like `192.168.1.100:8080`)

2. **Run tracker on PC:**
   ```bash
   python ball_tracker.py --phone 192.168.1.100
   ```

**Important:**
- Phone and PC must be on **same WiFi network**
- Keep phone steady and aimed at the ball
- Make sure good lighting

## Controls
- **Q** or **ESC** - Quit tracker
- Console shows detection stats when closed

## Output
- Green boxes around detected balls
- Red dots at ball center points
- Confidence score (0-100%)
- Detection stats at top of window

## Troubleshooting

**DroidCam won't connect**
- Open DroidCam app and check the "Start" button is green
- Phone and PC must be on **SAME WiFi network**
- Check the IP address shown in DroidCam (e.g., `10.4.5.254`)
- Try: `python ball_tracker.py --phone 10.4.5.254` (use exact IP)
- Restart DroidCam if it keeps disconnecting

**Still blurry with phone camera?**
- Clean phone camera lens
- Check lighting - YOLO needs good contrast
- Adjust phone distance/angle
- Make sure phone is held very steady

**"Failed to detect ball even with phone camera"**
- Make sure ball is clearly visible in frame
- Check lighting (YOLO works best in bright conditions)
- Ball must be white/black and roughly spherical
- Try moving ball to different distances

**Connection keeps dropping**
- Keep phone screen on (DroidCam needs it)
- Keep both devices on same WiFi
- Restart both phone and PC
