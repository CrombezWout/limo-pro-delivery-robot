#!/usr/bin/env python3
"""
LIMO Web Navigator - Simplified Version
Runs independently from the AI vision service.

Usage:
  Terminal 1: python3 test_yolos_vit_web.py --port 5000 --camera -1
  Terminal 2: python3 web_navigator.py

The QR code will link to the AI vision service on port 5000.
"""
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from tf2_ros import Buffer, TransformListener
import yaml
import os
import math
import threading
import time
import networkx as nx
import uvicorn
import subprocess
import urllib.request
import json
import socket
from io import BytesIO
from PIL import Image as PILImage
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

# --- CONFIGURATION ---
WAYPOINT_FILE = os.path.join(os.getcwd(), 'waypoints.yaml')
MAP_YAML = os.path.join(os.getcwd(), 'better_map3.yaml')
AI_VISION_PORT = 5000  # Port where test_yolos_vit_web.py runs separately

# Define safe connections (Graph)
WAYPOINT_GRAPH = {
    "top right": ["top middle"],
    "top middle": ["top right", "middle middle", "top left"],
    "middle middle": ["top middle", "right middle", "left middle"],
    "right middle": ["middle middle", "bottom right"],
    "top left": ["top middle"],
    "bottom right": ["right middle"],
    "left middle": ["middle middle"]
}


def get_local_ip():
    """Get the local IP address"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "localhost"


# --- ROS2 NODE ---
class RobotNavigator(Node):
    def __init__(self):
        super().__init__('web_robot_navigator')
        self._action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State
        self.current_status = "Ready"
        self.current_target = None
        self.stop_requested = False
        
        # Load Data
        self.known_waypoints = self.load_waypoints()
        self.graph = self.build_graph()
        self.map_meta = self.load_map_metadata()
        self.map_image_bytes = self.load_map_image()

    def load_waypoints(self):
        if not os.path.exists(WAYPOINT_FILE):
            print(f"Warning: {WAYPOINT_FILE} not found")
            return {}
        with open(WAYPOINT_FILE, 'r') as f:
            data = yaml.safe_load(f)
        return {wp['name']: wp for wp in data.get('waypoints', [])}

    def load_map_metadata(self):
        if not os.path.exists(MAP_YAML):
            return None
        with open(MAP_YAML, 'r') as f:
            return yaml.safe_load(f)

    def load_map_image(self):
        if not self.map_meta:
            return None
        img_name = self.map_meta['image']
        img_path = os.path.join(os.getcwd(), img_name)
        if not os.path.exists(img_path):
            return None
        
        try:
            img = PILImage.open(img_path)
            b = BytesIO()
            img.save(b, format="PNG")
            b.seek(0)
            return b.getvalue()  # Store as bytes, not BytesIO
        except Exception as e:
            print(f"Failed to load map image: {e}")
            return None

    def build_graph(self):
        G = nx.Graph()
        for name in self.known_waypoints:
            G.add_node(name)
        for start, end_list in WAYPOINT_GRAPH.items():
            if start not in self.known_waypoints:
                continue
            for end in end_list:
                if end in self.known_waypoints:
                    dist = self.calculate_distance(start, end)
                    G.add_edge(start, end, weight=dist)
        return G

    def calculate_distance(self, name1, name2):
        p1 = self.known_waypoints[name1]
        p2 = self.known_waypoints[name2]
        return math.hypot(p1['x'] - p2['x'], p1['y'] - p2['y'])

    def get_robot_pose(self):
        try:
            now = rclpy.time.Time()
            # Add timeout to allow buffer to populate/sync
            trans = self.tf_buffer.lookup_transform('map', 'base_link', now, Duration(seconds=1.0))
            return trans.transform.translation.x, trans.transform.translation.y
        except Exception as e:
            self.get_logger().warn(f"Could not get robot pose (TF Error): {e}")
            return None, None

    def get_closest_waypoint(self):
        rx, ry = self.get_robot_pose()
        if rx is None:
            return None
        
        closest = None
        min_dist = float('inf')
        
        for name, data in self.known_waypoints.items():
            dist = math.hypot(rx - data['x'], ry - data['y'])
            if dist < min_dist:
                min_dist = dist
                closest = name
        return closest

    def get_quaternion_from_yaw(self, yaw):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        return 0.0, 0.0, sy, cy

    def get_waypoints_with_pixels(self):
        """Return waypoints with pixel coordinates relative to map image"""
        if not self.map_meta:
            return self.known_waypoints
        
        res = self.map_meta['resolution']
        origin_x = self.map_meta['origin'][0]
        origin_y = self.map_meta['origin'][1]
        
        img_name = self.map_meta['image']
        img_path = os.path.join(os.getcwd(), img_name)
        width, height = 800, 600
        if os.path.exists(img_path):
            with PILImage.open(img_path) as im:
                width, height = im.size

        enhanced = {}
        for name, data in self.known_waypoints.items():
            grid_x = (data['x'] - origin_x) / res
            grid_y = (data['y'] - origin_y) / res
            pixel_y = height - grid_y
            
            enhanced[name] = {
                **data,
                "pixel_x": grid_x,
                "pixel_y": pixel_y,
                "left_pct": (grid_x / width) * 100,
                "top_pct": (pixel_y / height) * 100
            }
        return enhanced

    def cancel_goal(self):
        self.stop_requested = True
        self.current_status = "Stopping..."

    def _navigate_to_pose_blocking(self, pose_msg):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose_msg
        
        self.current_status = "Waiting for Nav2..."
        self._action_client.wait_for_server()
        
        self.current_status = "Sending Goal..."
        send_goal_future = self._action_client.send_goal_async(goal_msg)
        
        while not send_goal_future.done():
            if self.stop_requested:
                return False, "Cancelled"
            time.sleep(0.1)
            
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            return False, "Goal Rejected"
            
        self.current_status = "Moving..."
        get_result_future = goal_handle.get_result_async()
        
        while not get_result_future.done():
            if self.stop_requested:
                self.current_status = "Cancelling..."
                goal_handle.cancel_goal_async()
                return False, "Cancelled by user"
            time.sleep(0.5)
        
        result = get_result_future.result()
        if result.status == 4:  # SUCCEEDED
            return True, "Arrived"
        else:
            return False, f"Failed with status {result.status}"

    def run_mission(self, target_name):
        self.stop_requested = False
        self.current_target = target_name
        
        if target_name not in self.known_waypoints:
            self.current_status = f"Error: {target_name} unknown"
            return
            
        start_wp = self.get_closest_waypoint()
        if not start_wp:
            self.current_status = "Error: Robot lost (no TF)"
            return

        if start_wp == target_name:
            self.current_status = "Already at destination"
            return

        try:
            path = nx.shortest_path(self.graph, source=start_wp, target=target_name)
        except nx.NetworkXNoPath:
            self.current_status = f"No path {start_wp}->{target_name}"
            return

        self.current_status = f"Plan: {'->'.join(path)}"
        time.sleep(1)

        for step in path:
            if step == start_wp:
                continue
            if self.stop_requested:
                self.current_status = "Stopped by user"
                break
                
            self.current_status = f"Moving to {step}..."
            wp_data = self.known_waypoints[step]
            
            msg = PoseStamped()
            msg.header.frame_id = 'map'
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x = float(wp_data['x'])
            msg.pose.position.y = float(wp_data['y'])
            _, _, qz, qw = self.get_quaternion_from_yaw(float(wp_data['yaw']))
            msg.pose.orientation.z = qz
            msg.pose.orientation.w = qw
            
            success, info = self._navigate_to_pose_blocking(msg)
            
            if not success:
                self.current_status = f"Failed at {step}: {info}"
                return
        
        if not self.stop_requested:
            self.current_status = f"Arrived at {target_name}. Scanning..."
            self.scan_for_humans()
        
        if self.current_status != "HUMAN DETECTED!":
            self.current_target = None

    def scan_for_humans(self):
        """Rotate slowly and check for humans via AI service on port 5000"""
        print("Starting human scan...")
        
        angular_speed = 0.3
        rotations = 2
        duration = (2 * math.pi * rotations) / angular_speed
        
        start_time = time.time()
        twist = Twist()
        twist.angular.z = angular_speed
        
        while (time.time() - start_time) < duration:
            if self.stop_requested:
                break
                
            self.cmd_vel_pub.publish(twist)
            
            # Check AI service
            try:
                with urllib.request.urlopen(f"http://localhost:{AI_VISION_PORT}/stats", timeout=0.5) as response:
                    data = json.load(response)
                    if data.get('detections', 0) > 0:
                        self.stop_moving()
                        self.current_status = "HUMAN DETECTED!"
                        print("Human detected during scan!")
                        return
            except Exception:
                pass
                
            time.sleep(0.1)
            
        self.stop_moving()
        if not self.stop_requested:
            self.current_status = f"Scan complete at {self.current_target}"

    def stop_moving(self):
        self.cmd_vel_pub.publish(Twist())


# --- FASTAPI APP ---
app = FastAPI(title="LIMO Navigator")
navigator = None
mission_thread = None


@app.on_event("startup")
def startup_event():
    global navigator
    rclpy.init()
    navigator = RobotNavigator()
    
    spin_thread = threading.Thread(target=rclpy.spin, args=(navigator,), daemon=True)
    spin_thread.start()
    print("ROS2 Node Started")

    # Check if AI service is running (informational only)
    ai_running = False
    try:
        with urllib.request.urlopen(f"http://localhost:{AI_VISION_PORT}/stats", timeout=2.0) as response:
            if response.status == 200:
                ai_running = True
    except Exception:
        pass
    
    local_ip = get_local_ip()
    print("=" * 50)
    print(f"LIMO NAVIGATOR:  http://{local_ip}:8000")
    print(f"AI VISION:       http://{local_ip}:{AI_VISION_PORT}")
    if ai_running:
        print("                 ✓ AI service detected")
    else:
        print("                 ⚠ AI service not running")
        print(f"                 Start it with: python3 test_yolos_vit_web.py --port {AI_VISION_PORT}")
    print("=" * 50)


@app.on_event("shutdown")
def shutdown_event():
    global navigator
    if navigator:
        navigator.destroy_node()
    rclpy.shutdown()
    print("Web Navigator shut down.")


@app.get("/api/waypoints")
def get_waypoints():
    return navigator.get_waypoints_with_pixels()


@app.get("/api/map")
def get_map_image():
    if navigator.map_image_bytes:
        return StreamingResponse(BytesIO(navigator.map_image_bytes), media_type="image/png")
    raise HTTPException(status_code=404, detail="No map loaded")


@app.get("/api/status")
def get_status():
    return {
        "status": navigator.current_status,
        "target": navigator.current_target
    }


@app.post("/api/navigate/{name}")
def start_navigation(name: str):
    global mission_thread
    if mission_thread and mission_thread.is_alive():
        return {"status": "Busy, stop first"}
    
    mission_thread = threading.Thread(target=navigator.run_mission, args=(name,), daemon=True)
    mission_thread.start()
    return {"status": "Mission started", "target": name}


@app.post("/api/stop")
def stop_navigation():
    navigator.cancel_goal()
    return {"status": "Stop signal sent"}


# --- HTML FRONTEND ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>LIMO Fleet Commander</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #2563eb;
            --danger: #dc2626;
            --success: #16a34a;
            --dark: #0f172a;
            --light: #f8fafc;
            --surface: #ffffff;
        }
        
        * { box-sizing: border-box; margin: 0; padding: 0; }
        
        body { 
            font-family: 'Inter', sans-serif; 
            background: var(--light);
            color: var(--dark);
            height: 100vh;
            display: flex;
            flex-direction: column;
        }

        header {
            background: var(--dark);
            color: white;
            padding: 1rem 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
            z-index: 100;
        }
        .brand { font-weight: 800; font-size: 1.5rem; letter-spacing: -0.05em; }
        .status-badge {
            background: rgba(255,255,255,0.1);
            padding: 0.5rem 1rem;
            border-radius: 2rem;
            font-size: 0.875rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .status-dot { width: 8px; height: 8px; background: var(--success); border-radius: 50%; }

        main {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow-y: auto;
        }

        .map-section {
            background: #e2e8f0;
            position: relative;
            width: 100%;
            overflow: auto;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 60vh;
            flex-grow: 1;
            box-shadow: inset 0 0 20px rgba(0,0,0,0.1);
        }
        
        .map-wrapper {
            position: relative;
            box-shadow: 0 20px 25px -5px rgba(0,0,0,0.2);
            border-radius: 8px;
            overflow: visible;
            border: 4px solid white;
            margin: 20px;
        }
        
        #map-img {
            display: block;
            min-width: 800px;
            height: auto;
        }

        .controls-section {
            padding: 2rem;
            background: var(--light);
            border-top: 1px solid #e2e8f0;
            display: flex;
            justify-content: center;
        }

        .controls-card {
            background: var(--surface);
            border-radius: 1rem;
            padding: 1.5rem 3rem;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
            display: flex;
            align-items: center;
            gap: 4rem;
            max-width: 900px;
            width: 100%;
            justify-content: space-between;
        }

        .stop-btn {
            background: var(--danger);
            color: white;
            padding: 1.25rem 3rem;
            font-size: 1.25rem;
            font-weight: 700;
            border: none;
            border-radius: 0.75rem;
            cursor: pointer;
            transition: transform 0.1s, filter 0.2s;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            box-shadow: 0 10px 15px -3px rgba(220, 38, 38, 0.3);
            white-space: nowrap;
        }
        .stop-btn:active { transform: scale(0.98); }
        .stop-btn:hover { filter: brightness(110%); }

        .qr-section { 
            display: flex; 
            flex-direction: column; 
            align-items: center; 
        }
        .qr-label { 
            font-size: 0.75rem; 
            color: #64748b; 
            margin-bottom: 0.5rem; 
            font-weight: 600; 
            text-transform: uppercase; 
            letter-spacing: 0.05em;
        }
        #qrcode img { border: 1px solid #e2e8f0; padding: 0.5rem; border-radius: 0.5rem; }

        .waypoint-marker {
            position: absolute;
            background: transparent;
            color: #1e3a8a;
            text-shadow: 2px 2px 0px rgba(255,255,255,1), -1px -1px 0 #fff;
            padding: 0.5rem;
            font-size: 1rem;
            font-weight: 900;
            cursor: pointer;
            transform: translate(-50%, -50%);
            border: none;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            white-space: nowrap;
            z-index: 10;
        }
        
        .waypoint-marker:hover {
            transform: translate(-50%, -50%) scale(1.3);
            color: #dc2626;
            z-index: 100;
        }
        
        @media(max-width: 768px) {
            .controls-card { flex-direction: column-reverse; gap: 2rem; padding: 1.5rem; }
            .stop-btn { width: 100%; }
        }
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/qrcodejs/1.0.0/qrcode.min.js"></script>
</head>
<body>
    <header>
        <div class="brand">LIMO COMMANDER PRO</div>
        <div class="status-badge">
            <div class="status-dot"></div>
            <span id="status-text">Connecting...</span>
        </div>
    </header>

    <main>
        <section class="map-section">
            <div class="map-wrapper" id="map-container">
                <img id="map-img" src="/api/map" alt="SLAM Map">
            </div>
        </section>

        <section class="controls-section">
            <div class="controls-card">
                <button class="stop-btn" onclick="stopRobot()">EMERGENCY STOP</button>
                
                <div class="qr-section">
                    <div class="qr-label">Scan for AI Vision</div>
                    <div id="qrcode"></div>
                </div>
            </div>
        </section>
    </main>

    <script>
        // QR code points to AI vision service on port 5000
        const hostname = window.location.hostname;
        const ai_url = "http://" + hostname + ":5000";
        new QRCode(document.getElementById("qrcode"), {
            text: ai_url,
            width: 100,
            height: 100
        });

        const displayNames = {
            "top left": "James",
            "top middle": "Sarah",
            "top right": "Reception",
            "middle middle": "Coffee",
            "left middle": "Printer",
            "right middle": "Dave",
            "bottom right": "Meeting"
        };

        async function fetchStatus() {
            try {
                let res = await fetch('/api/status');
                let data = await res.json();
                document.getElementById('status-text').innerText = data.status;
            } catch(e) { console.error(e); }
        }

        async function loadWaypoints() {
            let res = await fetch('/api/waypoints');
            let data = await res.json();
            let container = document.getElementById('map-container');
            
            let old = container.getElementsByClassName('waypoint-marker');
            while(old[0]) { old[0].parentNode.removeChild(old[0]); }

            for (let name in data) {
                let wp = data[name];
                if (wp.left_pct !== undefined) {
                    let div = document.createElement('div');
                    div.className = 'waypoint-marker';
                    div.innerText = displayNames[name] || name;
                    div.style.left = wp.left_pct + '%';
                    div.style.top = wp.top_pct + '%';
                    div.onclick = () => navigateTo(name);
                    container.appendChild(div);
                }
            }
        }

        async function navigateTo(name) {
            let friendly = displayNames[name] || name;
            if(confirm("Navigate to " + friendly + "?")) {
                await fetch(`/api/navigate/${name}`, { method: 'POST' });
                fetchStatus();
            }
        }

        async function stopRobot() {
            await fetch('/api/stop', { method: 'POST' });
        }

        loadWaypoints();
        setInterval(fetchStatus, 1000);
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def read_root():
    return HTML_TEMPLATE


if __name__ == "__main__":
    # Only clean our own port
    try:
        subprocess.run(['fuser', '-k', '8000/tcp'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except:
        pass
    
    time.sleep(1)
    print("Starting Web Navigator on Port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)