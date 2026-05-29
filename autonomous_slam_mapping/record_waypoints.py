#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseStamped
import yaml
import os

"""
Tool to record waypoints from RViz.
Usage:
1. Run this script: python3 record_waypoints.py
2. In RViz, use 'Publish Point' tool to click locations on the map.
   (The point coordinates will be printed to the terminal and appended to waypoints.yaml)
   
   OR use '2D Nav Goal' to record position AND orientation (this might trigger robot movement if Nav2 is active, 
   so be careful or stop the navigator).
"""

class WaypointRecorder(Node):
    def __init__(self):
        super().__init__('waypoint_recorder')
        self.subscription_point = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.point_callback,
            10)
        
        self.subscription_goal = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_callback,
            10)
        
        self.file_path = 'waypoints.yaml'
        self.counter = 1
        print(f"Listening for points... Use 'Publish Point' or '2D Nav Goal' in RViz.")
        print(f"Waypoints will be appended to {os.path.abspath(self.file_path)}")

    def point_callback(self, msg):
        x = round(msg.point.x, 3)
        y = round(msg.point.y, 3)
        yaw = 0.0 # Default
        
        entry = {
            'name': f"point_{self.counter}",
            'x': x,
            'y': y,
            'yaw': yaw
        }
        self.append_to_file(entry)
        self.counter += 1

    def goal_callback(self, msg):
        # Extract yaw from quaternion
        import math
        q = msg.pose.orientation
        # sin(y/2) = z, cos(y/2) = w
        # yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        # strictly for z-axis rotation (planar)
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        yaw = round(math.atan2(siny_cosp, cosy_cosp), 3)
        
        x = round(msg.pose.position.x, 3)
        y = round(msg.pose.position.y, 3)
        
        entry = {
            'name': f"goal_{self.counter}",
            'x': x,
            'y': y,
            'yaw': yaw
        }
        self.append_to_file(entry)
        self.counter += 1

    def append_to_file(self, entry):
        print(f"Recorded: {entry}")
        
        # Determine format manually to preserve comments/structure if possible, 
        # but for simplicity we append text
        new_data = f"\n  - name: \"{entry['name']}\"\n    x: {entry['x']}\n    y: {entry['y']}\n    yaw: {entry['yaw']}"
        
        mode = 'a' if os.path.exists(self.file_path) else 'w'
        with open(self.file_path, mode) as f:
            if mode == 'w':
                f.write("waypoints:")
            f.write(new_data)
        
        print(f"Saved to {self.file_path}")

def main(args=None):
    rclpy.init(args=args)
    node = WaypointRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == '__main__':
    main()
