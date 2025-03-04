import rospy
from taskspace_control_examples import ControllerManagerClient

if __name__ == "__main__":
    rospy.init_node("start_postioner_controller_node")
    client = ControllerManagerClient()
    start_controllers = ["positioner_controller"]
    stop_controllers = ["position_trajectory_controller"]
    client.switch_controller(start_controllers, stop_controllers)
    rospy.loginfo("Started positioner controller")
