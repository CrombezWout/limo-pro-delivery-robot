#!/usr/bin/env python3
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from tf2_ros import Buffer, TransformListener
import yaml
import os
import math
import sys
import networkx as nx 

"""
SMART WAYPOINT NAVIGATOR
------------------------
This script allows you to define "Safe Paths" between waypoints so the robot
navigates around furniture like a train on tracks, rather than going straight.

USAGE:
1. Define your connections in the 'WAYPOINT_GRAPH' below.
2. Run: python3 smart_navigator.py
"""

# DEFINE YOUR SAFE CONNECTIONS HERE
# Format: "from_point": ["to_point_A", "to_point_B"]
# Use the exact names from your waypoints.yaml
WAYPOINT_GRAPH = {
    "top right": ["top middle"],
    "top middle": ["top right", "middle middle", "top left"],
    "middle middle": ["top middle", "right middle", "left middle"],
    "right middle": ["middle middle", "bottom right"],
    "top left": ["top middle"],
    "bottom right": ["right middle"],
    "left middle": ["middle middle"]
}

class SmartNavigator(Node):

    def __init__(self):
        super().__init__('smart_navigator')
        self._action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        
        # TF Listener to know where the robot is
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Internal State
        self.known_waypoints = {} # Dict of name -> coords

    def get_current_pose(self):
        try:
            # Look up transform from map to base_link
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            return trans.transform.translation.x, trans.transform.translation.y
        except Exception as e:
            self.get_logger().warn(f"Could not get current pose: {e}")
            return None, None

    def get_closest_waypoint(self):
        x, y = self.get_current_pose()
        if x is None: return None
        
        closest_name = None
        min_dist = float('inf')

        for name, data in self.known_waypoints.items():
            dist = math.sqrt((x - data['x'])**2 + (y - data['y'])**2)
            if dist < min_dist:
                min_dist = dist
                closest_name = name
        
        # If we are really far from everything (> 3 meters), maybe we are "Lost"
        # but let's just return the closest for now.
        return closest_name

    def navigate_to(self, pose):
        print("Waiting for Nav2...")
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            print("Nav2 not available!")
            return False

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose

        send_goal_future = self._action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future)
        goal_handle = send_goal_future.result()
        
        if not goal_handle.accepted:
            print('Goal rejected.')
            return False

        print('Moving...')
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        
        status = result_future.result().status
        return status == 4 # SUCCEEDED

def get_quaternion_from_yaw(yaw):
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    return 0.0, 0.0, qz, qw

def load_waypoints(filepath):
    if not os.path.exists(filepath): return {}
    with open(filepath, 'r') as f:
        try:
            data = yaml.safe_load(f)
            if not data: return {}
            # Convert list to dict for easier graph lookup
            wp_dict = {}
            for wp in data.get('waypoints', []):
                wp_dict[wp['name']] = wp
            return wp_dict
        except: return {}

def main():
    rclpy.init()
    navigator = SmartNavigator()
    
    # 1. Load Waypoints
    wp_file = os.path.join(os.getcwd(), 'waypoints.yaml')
    navigator.known_waypoints = load_waypoints(wp_file)
    
    if not navigator.known_waypoints:
        print("No waypoints found!")
        return

    # 2. Build Graph
    G = nx.Graph() # Use Graph (undirected) or DiGraph (directed)? 
    # User implies Directed ("for middle we go top right"). Let's use Undirected for flexibility usually, 
    # but DiGraph gives more control. Let's start with Undirected (safe paths are usually bidirectional).
    G = nx.Graph() 
    
    # Add nodes
    for name in navigator.known_waypoints:
        G.add_node(name)
    
    # Add edges from Configuration
    for start, ends in WAYPOINT_GRAPH.items():
        if start in navigator.known_waypoints:
            for end in ends:
                if end in navigator.known_waypoints:
                    G.add_edge(start, end)

    print("\n--------------------------------")
    print(" SMART NAVIGATOR ONLINE")
    print("--------------------------------")
    print("The robot will now hop from waypoint to waypoint to avoid obstacles.")
    print("Ensure 'WAYPOINT_GRAPH' in the script matches your safe paths.")
    print("--------------------------------\n")

    while True:
        # Determine Start Point
        print("Locating robot...")
        # dedicated spin to get tf
        for _ in range(10): rclpy.spin_once(navigator, timeout_sec=0.1)
        
        start_wp = navigator.get_closest_waypoint()
        if not start_wp:
            print("Warning: Could not determine location. Assuming closest is 'top right' (default).")
            start_wp = list(navigator.known_waypoints.keys())[0]
        else:
            print(f"Robot appears to be at/near: {start_wp}")

        # Select Target
        print("\nDestinations:")
        keys = list(navigator.known_waypoints.keys())
        for i, k in enumerate(keys):
            print(f"{i}: {k}")
        
        sel = input(f"\nEnter index to go to (curr: {start_wp}): ")
        if sel == 'x': break
        
        try:
            target_wp = keys[int(sel)]
        except:
            print("Invalid index.")
            continue

        if target_wp == start_wp:
            print("Already there!")
            continue

        # Plan Path
        try:
            path = nx.shortest_path(G, source=start_wp, target=target_wp)
            print(f"\nPLANNING ROUTE: {' -> '.join(path)}")
        except nx.NetworkXNoPath:
            print(f"Error: No safe path defined between {start_wp} and {target_wp} in script graph!")
            print("Going direct (unsafe)...")
            path = [target_wp]

        # Execute Path
        for step in path:
            if step == start_wp: continue # Skip start
            
            print(f"Executing leg: Going to {step}...")
            data = navigator.known_waypoints[step]
            
            msg = PoseStamped()
            msg.header.frame_id = 'map'
            msg.header.stamp = navigator.get_clock().now().to_msg()
            msg.pose.position.x = float(data['x'])
            msg.pose.position.y = float(data['y'])
            _, _, qz, qw = get_quaternion_from_yaw(float(data['yaw']))
            msg.pose.orientation.z = qz
            msg.pose.orientation.w = qw
            
            success = navigator.navigate_to(msg)
            
            # --- ROBUSTNESS CHECK ---
            # If Nav2 failed, check if we are "close enough" (e.g. 40cm)
            if not success:
                # Refresh TF
                for _ in range(5): rclpy.spin_once(navigator, timeout_sec=0.05)
                cx, cy = navigator.get_current_pose()
                if cx is not None:
                    dist_to_goal = math.sqrt((cx - float(data['x']))**2 + (cy - float(data['y']))**2)
                    print(f"Goal status failed, but distance to goal is {dist_to_goal:.2f}m")
                    if dist_to_goal < 0.45: # Tolerating up to 45cm error for intermediate points
                        print("Close enough! Continuing to next leg...")
                        success = True
            # ------------------------

            if not success:
                print("Failed to reach intermediate waypoint! Stopping.")
                break
        
        print("Trip complete.")

    navigator.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
