#!/usr/bin/env python3
"""
YOLOS-Tiny Web Viewer - Pure Vision Transformer Detection
With LIMO Robot Stats (Battery, Power, Runtime)

Run standalone: python3 test_yolos_vit_web.py --port 5000 --camera -1
"""
from yolos_trt_detector import TRTYOLOSDetector
import cv2
import numpy as np
import time
import torch
from PIL import Image
import threading
from flask import Flask, Response, render_template_string, jsonify

print("="*60)
print("YOLOS-Tiny Web Viewer - Pure Vision Transformer")
print("="*60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print("="*60)

# --- ROS 2 Integration ---
ROS_AVAILABLE = False
LIMO_STATUS_AVAILABLE = False
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage
    from sensor_msgs.msg import BatteryState
    from cv_bridge import CvBridge
    ROS_AVAILABLE = True
    print("✓ ROS 2 libraries detected")
    
    # Try to import LIMO status message
    try:
        from limo_msgs.msg import LimoStatus
        LIMO_STATUS_AVAILABLE = True
        print("✓ LIMO status messages available")
    except ImportError:
        print("⚠ limo_msgs not found - listing battery info from standard topic only if available")
        LIMO_STATUS_AVAILABLE = False
        
except ImportError as e:
    print(f"⚠ ROS 2 not available: {e}")

ros_frame = None
ros_frame_lock = threading.Lock()
ros_node = None

# LIMO robot stats
limo_stats = {
    'battery_voltage': 0.0,
    'battery_percent': 0,
    'battery_current': 0.0,
    'vehicle_state': 0,
    'control_mode': 0,
    'error_code': 0,
    'motion_mode': 0,
    'last_update': 0
}
limo_stats_lock = threading.Lock()

# Battery constants
# Auto-detected based on voltage


class RosSystemNode(Node):
    def __init__(self):
        super().__init__('yolos_system_node')
        
        # Camera subscription
        self.subscription = self.create_subscription(
            RosImage,
            '/camera/color/image_raw',
            self.camera_callback,
            10)
        self.bridge = CvBridge()
        self.get_logger().info('Subscribed to /camera/color/image_raw')
        
        # LIMO status subscription
        if LIMO_STATUS_AVAILABLE:
            self.limo_sub = self.create_subscription(
                LimoStatus,
                '/limo_status',
                self.limo_status_callback,
                10)
            self.get_logger().info('Subscribed to /limo_status')
            
        # Standard battery state subscription (Fallback)
        self.battery_sub = self.create_subscription(
            BatteryState,
            '/battery_state',
            self.battery_state_callback,
            10)
        self.get_logger().info('Subscribed to /battery_state')

    def camera_callback(self, msg):
        global ros_frame
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            with ros_frame_lock:
                ros_frame = frame
        except:
            pass

    def update_battery_logic(self, voltage):
        # Auto-detect voltage range logic
        if voltage < 15.0: # Standard LIMO (3S LiPo ~12.6V)
            min_v = 10.5
            max_v = 12.6
        else: # LIMO Pro (6S LiPo ~25.2V)
            min_v = 21.0
            max_v = 25.2
            
        pct = 0
        if voltage >= max_v:
            pct = 100
        elif voltage <= min_v:
            pct = 0
        else:
            pct = int((voltage - min_v) / (max_v - min_v) * 100)
        return pct

    def battery_state_callback(self, msg):
        global limo_stats
        with limo_stats_lock:
            # Only update if we haven't received LimoStatus recently (prefer LimoStatus as it has more info)
            if (time.time() - limo_stats['last_update']) > 2.0:
                limo_stats['battery_voltage'] = msg.voltage
                # Handle percentage (some drivers send 0-1, others 0-100)
                if msg.percentage > 0:
                     limo_stats['battery_percent'] = int(msg.percentage * 100) if msg.percentage <= 1.0 else int(msg.percentage)
                else:
                     limo_stats['battery_percent'] = self.update_battery_logic(msg.voltage)
                limo_stats['last_update'] = time.time()

    def limo_status_callback(self, msg):
        global limo_stats
        with limo_stats_lock:
            limo_stats['battery_voltage'] = msg.battery_voltage
            limo_stats['vehicle_state'] = msg.vehicle_state
            limo_stats['control_mode'] = msg.control_mode
            limo_stats['error_code'] = msg.error_code
            limo_stats['motion_mode'] = msg.motion_mode
            limo_stats['last_update'] = time.time()
            
            # Calculate battery percentage from voltage
            limo_stats['battery_percent'] = self.update_battery_logic(msg.battery_voltage)


def start_ros_client():
    if not ROS_AVAILABLE:
        return
    try:
        if not rclpy.ok():
            rclpy.init()
        global ros_node
        ros_node = RosSystemNode()
        t = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
        t.start()
        print("✓ ROS node started")
    except Exception as e:
        print(f"Failed to start ROS node: {e}")

if ROS_AVAILABLE:
    start_ros_client()

# --- Flask App ---
app = Flask(__name__)

# Global state
detector = None
camera = None
fps_history = []
detection_count = 0
target_class = 'person'

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>YOLOS-Tiny - LIMO Vision</title>
    <style>
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            margin: 0; padding: 20px;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white; text-align: center;
            min-height: 100vh;
        }
        h1 { color: #fff; text-shadow: 2px 2px 4px rgba(0,0,0,0.5); font-size: 2em; margin-bottom: 10px; }
        
        .dashboard {
            display: flex;
            justify-content: center;
            gap: 15px;
            margin: 15px auto;
            flex-wrap: wrap;
            max-width: 900px;
        }
        
        .stat-box {
            background: rgba(255,255,255,0.1);
            padding: 15px 25px; border-radius: 15px;
            border: 2px solid rgba(255,255,255,0.2);
            min-width: 100px;
        }
        .stat-value { font-size: 1.8em; font-weight: bold; color: #FFD700; }
        .stat-label { font-size: 0.8em; color: rgba(255,255,255,0.7); margin-top: 5px; }
        
        /* Battery styling */
        .battery-box {
            background: linear-gradient(135deg, rgba(0,100,0,0.3) 0%, rgba(0,50,0,0.3) 100%);
            border-color: #00ff00;
        }
        .battery-box.warning {
            background: linear-gradient(135deg, rgba(255,165,0,0.3) 0%, rgba(200,100,0,0.3) 100%);
            border-color: #ffa500;
        }
        .battery-box.critical {
            background: linear-gradient(135deg, rgba(255,0,0,0.3) 0%, rgba(150,0,0,0.3) 100%);
            border-color: #ff4444;
            animation: pulse-red 1s infinite;
        }
        @keyframes pulse-red {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.7; }
        }
        
        .battery-bar {
            width: 100%;
            height: 20px;
            background: rgba(0,0,0,0.3);
            border-radius: 10px;
            overflow: hidden;
            margin-top: 8px;
        }
        .battery-fill {
            height: 100%;
            background: linear-gradient(90deg, #00ff00, #88ff00);
            transition: width 0.5s, background 0.5s;
            border-radius: 10px;
        }
        .battery-fill.warning { background: linear-gradient(90deg, #ffa500, #ffcc00); }
        .battery-fill.critical { background: linear-gradient(90deg, #ff0000, #ff4444); }
        
        .limo-stats {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin: 10px auto;
            flex-wrap: wrap;
        }
        .limo-stat {
            background: rgba(0,0,0,0.3);
            padding: 8px 15px;
            border-radius: 20px;
            font-size: 0.85em;
        }
        .limo-stat span { color: #00ffff; font-weight: bold; }
        
        #stream {
            max-width: 95%; 
            max-height: 50vh;
            border: 3px solid rgba(255,255,255,0.3);
            border-radius: 15px; 
            margin-top: 15px;
        }
        
        .badge {
            display: inline-block; background: rgba(255,255,255,0.15);
            color: white; padding: 6px 15px; border-radius: 20px;
            font-weight: bold; margin: 3px; font-size: 0.85em;
        }
        .vit-badge { background: linear-gradient(135deg, #FF6B6B 0%, #FFE66D 100%); color: #000; }
        
        .controls { margin: 15px 0; }
        button {
            background: rgba(255,255,255,0.2); border: 2px solid rgba(255,255,255,0.4);
            color: white; padding: 10px 25px; margin: 3px; border-radius: 25px;
            font-size: 0.95em; font-weight: bold; cursor: pointer;
        }
        button:hover { background: rgba(255,255,255,0.3); }
        button.active { background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%); color: #000; }
        
        .status-row {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 10px;
            margin: 10px 0;
        }
        .status-dot { 
            width: 10px; height: 10px; border-radius: 50%; 
            background: #00ff00;
            box-shadow: 0 0 10px #00ff00;
        }
        .status-dot.error { background: #ff4444; box-shadow: 0 0 10px #ff4444; }
        
        .footer { margin-top: 20px; font-size: 0.8em; color: rgba(255,255,255,0.5); }
    </style>
</head>
<body>
    <h1>🤖 LIMO Vision - YOLOS-Tiny</h1>
    
    <div class="status-row">
        <span class="status-dot" id="status-dot"></span>
        <span id="status-text">Connecting...</span>
    </div>
    
    <!-- LIMO Robot Stats -->
    <div class="dashboard">
        <div class="stat-box battery-box" id="battery-box">
            <div class="stat-value"><span id="battery-percent">--</span>%</div>
            <div class="stat-label">🔋 Battery</div>
            <div class="battery-bar">
                <div class="battery-fill" id="battery-fill" style="width: 0%"></div>
            </div>
        </div>
        <div class="stat-box">
            <div class="stat-value"><span id="voltage">--</span>V</div>
            <div class="stat-label">⚡ Voltage</div>
        </div>
        <div class="stat-box">
            <div class="stat-value" id="fps">--</div>
            <div class="stat-label">📊 FPS</div>
        </div>
        <div class="stat-box">
            <div class="stat-value" id="detections">--</div>
            <div class="stat-label">👁️ Detections</div>
        </div>
    </div>
    
    <div class="limo-stats">
        <div class="limo-stat">Mode: <span id="motion-mode">--</span></div>
        <div class="limo-stat">Control: <span id="control-mode">--</span></div>
        <div class="limo-stat">State: <span id="vehicle-state">--</span></div>
    </div>
    
    <div>
        <span class="badge vit-badge">Vision Transformer</span>
        <span class="badge">TensorRT FP16</span>
        <span class="badge">Jetson Orin</span>
        <span class="badge">LIMO Pro</span>
    </div>
    
    <div class="controls">
        <button id="btn-person" class="active" onclick="setClass('person')">👤 Person</button>
        <button id="btn-all" onclick="setClass('all')">🎯 All</button>
    </div>
    
    <img id="stream" alt="YOLOS Stream">
    
    <div class="footer">
        YOLOS-Tiny • TensorRT • ROS 2 • LIMO Pro
    </div>
    
    <script>
        const streamImg = document.getElementById('stream');
        const statusDot = document.getElementById('status-dot');
        const statusText = document.getElementById('status-text');
        
        const motionModes = ['4WD', 'Ackermann', 'Mecanum', 'Unknown'];
        const controlModes = ['Standby', 'CAN', 'Serial', 'Remote'];
        const vehicleStates = ['Normal', 'E-Stop', 'Error'];
        
        function setClass(cls) {
            fetch('/set_class/' + cls).then(r => r.json()).then(data => {
                document.getElementById('btn-person').classList.toggle('active', cls === 'person');
                document.getElementById('btn-all').classList.toggle('active', cls === 'all');
            });
        }
        
        function updateBatteryUI(percent, voltage) {
            const box = document.getElementById('battery-box');
            const fill = document.getElementById('battery-fill');
            
            fill.style.width = percent + '%';
            
            // Remove all classes
            box.classList.remove('warning', 'critical');
            fill.classList.remove('warning', 'critical');
            
            if (percent <= 15) {
                box.classList.add('critical');
                fill.classList.add('critical');
            } else if (percent <= 30) {
                box.classList.add('warning');
                fill.classList.add('warning');
            }
        }
        
        // Frame loading
        function loadFrame() {
            const img = new Image();
            img.onload = function() {
                streamImg.src = this.src;
                statusDot.classList.remove('error');
                statusText.textContent = 'Connected';
                setTimeout(loadFrame, 10);
            };
            img.onerror = function() {
                statusDot.classList.add('error');
                statusText.textContent = 'Reconnecting...';
                setTimeout(loadFrame, 1000);
            };
            img.src = '/frame?' + Date.now();
        }
        loadFrame();
        
        // Poll stats
        setInterval(() => {
            fetch('/stats').then(r => r.json()).then(data => {
                document.getElementById('fps').textContent = data.fps.toFixed(1);
                document.getElementById('detections').textContent = data.detections;
            }).catch(() => {});
            
            // Poll LIMO stats
            fetch('/limo_stats').then(r => r.json()).then(data => {
                document.getElementById('battery-percent').textContent = data.battery_percent;
                document.getElementById('voltage').textContent = data.battery_voltage.toFixed(1);
                
                document.getElementById('motion-mode').textContent = motionModes[data.motion_mode] || 'Unknown';
                document.getElementById('control-mode').textContent = controlModes[data.control_mode] || 'Unknown';
                document.getElementById('vehicle-state').textContent = vehicleStates[data.vehicle_state] || 'Unknown';
                
                updateBatteryUI(data.battery_percent, data.battery_voltage);
            }).catch(() => {});
        }, 1000);
    </script>
</body>
</html>
"""


def draw_detections(frame, detections):
    result = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det['box']
        score = det['score']
        cls = det['class']
        color = (0, 215, 255) if cls == 'person' else (255, 150, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = f"{cls}: {score:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(result, (x1, y1 - 25), (x1 + w + 10, y1), color, -1)
        cv2.putText(result, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return result


# Cache for latest processed frame
latest_frame_jpg = None
latest_frame_lock = threading.Lock()


def frame_processor():
    """Background thread that continuously processes frames"""
    global detector, camera, fps_history, detection_count, target_class, ros_frame, latest_frame_jpg
    
    print("Frame processor started")
    
    while True:
        try:
            frame = None
            
            # Try hardware camera
            if camera is not None:
                success, cam_frame = camera.read()
                if success:
                    frame = cam_frame
            
            # Try ROS topic
            if frame is None and ROS_AVAILABLE:
                with ros_frame_lock:
                    if ros_frame is not None:
                        frame = ros_frame.copy()
            
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                msg = "WAITING FOR CAMERA..." if ROS_AVAILABLE else "NO CAMERA"
                cv2.putText(frame, msg, (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    with latest_frame_lock:
                        latest_frame_jpg = buffer.tobytes()
                time.sleep(0.1)
                continue
            
            # Run detection
            frame_start = time.time()
            detections = detector.detect(frame, conf_threshold=0.5, target_class=target_class)
            inference_time = time.time() - frame_start
            
            # Update stats
            fps = 1.0 / inference_time if inference_time > 0 else 0
            fps_history.append(fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            detection_count = len(detections)
            
            # Draw results
            result = draw_detections(frame, detections)
            
            # Get battery info for overlay
            with limo_stats_lock:
                batt_pct = limo_stats['battery_percent']
                batt_v = limo_stats['battery_voltage']
            
            # Overlay
            avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
            cv2.rectangle(result, (10, 10), (280, 90), (0, 0, 0), -1)
            cv2.putText(result, "YOLOS-Tiny (ViT)", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
            cv2.putText(result, f"FPS: {avg_fps:.1f} | {detection_count} det", (20, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Battery on overlay
            batt_color = (0, 255, 0) if batt_pct > 30 else ((0, 165, 255) if batt_pct > 15 else (0, 0, 255))
            cv2.putText(result, f"Battery: {batt_pct}% ({batt_v:.1f}V)", (20, 78),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, batt_color, 1)
            
            # Encode to JPEG
            ret, buffer = cv2.imencode('.jpg', result, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                with latest_frame_lock:
                    latest_frame_jpg = buffer.tobytes()
                    
        except Exception as e:
            print(f"Frame processor error: {e}")
            time.sleep(0.1)


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/frame')
def get_frame():
    """Return single JPEG frame"""
    with latest_frame_lock:
        if latest_frame_jpg is not None:
            return Response(latest_frame_jpg, mimetype='image/jpeg')
    
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Starting...", (220, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    _, buffer = cv2.imencode('.jpg', placeholder)
    return Response(buffer.tobytes(), mimetype='image/jpeg')


@app.route('/stats')
def stats():
    global fps_history, detection_count
    avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
    return jsonify({'fps': avg_fps, 'detections': detection_count})


@app.route('/limo_stats')
def get_limo_stats():
    """Return LIMO robot stats"""
    with limo_stats_lock:
        stats = limo_stats.copy()
    
    # Check if data is stale (no update in 5 seconds)
    is_connected = (time.time() - stats['last_update']) < 5 if stats['last_update'] > 0 else False
    
    return jsonify({
        'battery_voltage': stats['battery_voltage'],
        'battery_percent': stats['battery_percent'],
        'vehicle_state': stats['vehicle_state'],
        'control_mode': stats['control_mode'],
        'motion_mode': stats['motion_mode'],
        'error_code': stats['error_code'],
        'is_connected': is_connected
    })


@app.route('/set_class/<cls>')
def set_class(cls):
    global target_class
    target_class = cls
    return jsonify({'class': cls})


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


def find_camera():
    print("\nSearching for cameras...")
    for idx in [0, 1, 2, 4, 6]:
        print(f"  Trying camera {idx}...", end=' ')
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Found!")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap, idx
            cap.release()
            print("can't read")
        else:
            print("not available")
    print("\n⚠️  No camera found!")
    return None, -1


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=-1)
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    
    # Initialize TensorRT detector
    print("\nInitializing TensorRT detector...")
    detector = TRTYOLOSDetector("yolos_tiny_512_fp16.engine")
    print("✓ Detector ready")
    
    # Open camera
    if args.camera >= 0:
        print(f"\nOpening camera {args.camera}...")
        camera = cv2.VideoCapture(args.camera)
        if not camera.isOpened():
            camera, _ = find_camera()
        else:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        camera, _ = find_camera()
    
    if camera is None and ROS_AVAILABLE:
        print("Will use ROS topic /camera/color/image_raw")
    
    # Start frame processor thread
    processor_thread = threading.Thread(target=frame_processor, daemon=True)
    processor_thread.start()
    
    # Get IP
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 1))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    print("\n" + "="*60)
    print(f"LIMO Vision: http://{local_ip}:{args.port}")
    print("="*60)
    
    app.run(host='0.0.0.0', port=args.port, threaded=False, debug=False)