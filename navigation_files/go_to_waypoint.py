#! /usr/bin/env python3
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

"""
Go to a specific Waypoint (Continuous Mode)
1. Run: python3 go_to_waypoint.py
2. Select the waypoint from the list
3. Robot goes there.
4. Repeat.
"""

class WaypointNavigator(Node):

    def __init__(self):
        super().__init__('waypoint_navigator')
        self._action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        
        # TF Listener to get robot current position
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def get_current_pose(self):
        try:
            # Check latest available transform
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            return trans.transform.translation.x, trans.transform.translation.y
        except Exception as e:
            self.get_logger().info('Could not get current pose, using (0,0) assumption or waiting...')
            return None, None

    def navigate_to(self, pose):
        print("Waiting for Nav2 action server...")
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            print("Action server 'navigate_to_pose' not available!")
            return False

        # --- IGNORE YAW MODIFICATION ---
        # We can't tell Nav2 to completely "ignore" yaw in the goal message structure easily
        # without changing the planner config (GoalAlign/RotateToGoal critics).
        # HOWEVER, we can set the goal orientation to be the same as the robot's current 
        # orientation (or just 0 if omni, but LIMO is diff drive).
        # OR better: The user just wants to get to X,Y.
        
        # NOTE: Changing nav2 parameters dynamically is hard. 
        # But we can relax the success check.
        # Actually, simply sending a goal REQUIREs an orientation.
        # If "yaw doesn't matter", usually we calculate the yaw pointing 
        # from Start -> Goal so the robot drives forward into it comfortably.
        # Let's do that! Point the goal direction FROM current pose TO target.
        
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose

        print("Sending goal...")
        send_goal_future = self._action_client.send_goal_async(goal_msg)
        
        # Wait for the goal to be accepted
        rclpy.spin_until_future_complete(self, send_goal_future)
        goal_handle = send_goal_future.result()
        
        if not goal_handle.accepted:
            print('Goal was rejected by server.')
            return False

        print('Goal accepted. Moving to waypoint...')
        
        # Wait for the result (navigation to complete)
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        
        result = result_future.result()
        status = result.status
        
        if status == 4: # SUCCEEDED
            print("Reached waypoint successfully!")
            return True
        else:
            print(f"Goal failed with status: {status}")
            return False

def get_quaternion_from_yaw(yaw):
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    return 0.0, 0.0, qz, qw

def load_waypoints(filepath):
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return []
    
    with open(filepath, 'r') as f:
        try:
            data = yaml.safe_load(f)
            if data is None: return []
            return data.get('waypoints', [])
        except yaml.YAMLError as e:
            print(f"Error parsing YAML: {e}")
            return []

def main():
    rclpy.init()
    
    # Setup Node
    navigator = WaypointNavigator()

    # Load waypoints
    waypoints_file = os.path.join(os.getcwd(), 'waypoints.yaml')
    
    while True:
        # Reload each time in case file changes? No, simpler to load once.
        # But if user records new ones, maybe reload? Let's just reload.
        waypoints = load_waypoints(waypoints_file)

        if not waypoints:
            print("No waypoints found in waypoints.yaml")
            return

        # Interactive Selection
        print("\nAvailable Waypoints:")
        print("--------------------")
        for i, wp in enumerate(waypoints):
            name = wp.get('name', f'Point {i+1}')
            print(f"{i}: {name} (x={wp['x']}, y={wp['y']})")
        print("x: EXIT")
        print("--------------------")

        # Allow TF buffer to fill
        rclpy.spin_once(navigator, timeout_sec=0.1)

        try:
            selection = input("\nEnter waypoint index (or 'x' to exit): ")
            
            if selection.lower() == 'x':
                print("Exiting.")
                break

            index = int(selection)
            if 0 <= index < len(waypoints):
                target_wp = waypoints[index]
                
                # Get current position to calculate approach angle
                cur_x, cur_y = navigator.get_current_pose()
                target_x = float(target_wp['x'])
                target_y = float(target_wp['y'])
                
                target_yaw = 0.0
                if cur_x is not None:
                    # Calculate angle from Robot -> Target
                    dx = target_x - cur_x
                    dy = target_y - cur_y
                    target_yaw = math.atan2(dy, dx)
                    print(f"Calculated Approach Yaw: {target_yaw:.2f} rad (facing target)")
                else:
                    target_yaw = float(target_wp['yaw']) # Fallback
                
                # Construct Pose
                msg = PoseStamped()
                msg.header.frame_id = 'map'
                msg.header.stamp = navigator.get_clock().now().to_msg()
                msg.pose.position.x = target_x
                msg.pose.position.y = target_y
                
                _, _, qz, qw = get_quaternion_from_yaw(target_yaw)
                print(f"\nNavigating to '{target_wp.get('name', 'selected point')}'...")
                navigator.navigate_to(msg)
                
            else:
                print("Invalid index. Please try again.")
        
        except ValueError:
            print("Please enter a valid number.")
        except KeyboardInterrupt:
            print("\nExiting.")
            break
            
    navigator.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
