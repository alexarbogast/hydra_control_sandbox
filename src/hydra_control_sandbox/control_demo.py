import numpy as np
import rospy

from geometry_msgs.msg import Point, Vector3, Quaternion
from coordinated_control_msgs.msg import AxiallySymmetricSetpoint

from std_msgs.msg import ColorRGBA
from coordinated_motion_examples import (
    ControllerClient,
    JointControllerClient,
    ControllerManagerClient,
    PathVisualization,
)
from coordinated_motion_examples.path import linear_path, hypotrochoid

LINEAR_VELOCITY = 0.300


class ControlDemo(object):
    def __init__(self):
        controller_name = rospy.get_param("~controller")
        self.arm_id = rospy.get_param("~arm_id")

        self.controller_client = ControllerClient(controller_name)
        self.joint_controller_client = JointControllerClient(
            "position_trajectory_controller"
        )

        self.controller_manager_client = ControllerManagerClient()
        self.path_viz = PathVisualization(
            0.007, ColorRGBA(0.96, 0.38, 0.21, 1.0), self.arm_id
        )

    def execute_path(self, f, f_dot, offset, tt):
        rate = rospy.Rate(1000)
        setpoint = AxiallySymmetricSetpoint()
        setpoint.pose.orientation = Quaternion(0.0, 1.0, 0.0, 0.0)

        # travel to start
        pose = self.controller_client.get_pose()
        if pose is None:
            return
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Point(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.controller_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Point(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.controller_client.publish_setpoint(setpoint)
            rate.sleep()
