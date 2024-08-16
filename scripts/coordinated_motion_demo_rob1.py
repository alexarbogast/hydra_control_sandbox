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
# from coordinated_motion_examples import PathVisualization, CoordinatedMotionClient

NS = "rob1"
LINEAR_VELOCITY = 0.150


# def linear_path(start, end, vel):
#     diff = end - start
#     path_len = np.linalg.norm(diff)
#     u = diff / path_len
#     dur = path_len / vel
#
#     f = lambda t: start + t * diff
#     f_dot = lambda t: vel * u
#     return f, f_dot, dur
#
#
# def hypotrochoid(scaling):
#     # https://www.desmos.com/calculator/r3ltep03hx
#     f = lambda t: scaling * np.array(
#         [
#             2 * np.cos(t) + 4.5 * np.cos(2 / 3 * t),
#             2 * np.sin(t) - 4.5 * np.sin(2 / 3 * t),
#             0,
#         ]
#     )
#     f_dot = lambda t: scaling * np.array(
#         [
#             -2 * np.sin(t) - 3 * np.sin(2 / 3 * t),
#             2 * np.cos(t) - 3 * np.cos(2 / 3 * t),
#             0,
#         ]
#     )
#     return f, f_dot


def lemniscate(scaling):
    # https://www.desmos.com/calculator/o2pim8dzap
    def f(t):
        a = np.cos(t)
        b = np.sin(t)
        return scaling * np.array([a / (1 + b**2), a * b / (1 + b**2), 0])

    def f_dot(t):
        a = np.cos(t)
        b = np.sin(t)
        return scaling * np.array(
            [
                -(b * (b**2 + 2 * a**2 + 1)) / (b**2 + 1) ** 2,
                -(b**4 + (a**2 + 1) * b**2 - a**2) / (b**2 + 1) ** 2,
                0,
            ]
        )

    return f, f_dot


def rose_curve3(scaling):
    # https://www.desmos.com/calculator/5lqwecg4ro
    f = lambda t: scaling * np.array(
        [np.cos(3 * t) * np.cos(t), np.cos(3 * t) * np.sin(t), 0.0]
    )
    f_dot = lambda t: scaling * np.array(
        [
            -np.cos(3 * t) * np.sin(t) - 3 * np.sin(3 * t) * np.cos(t),
            np.cos(3 * t) * np.cos(t) - 3 * np.sin(3 * t) * (np.sin(t)),
            0.0,
        ]
    )
    return f, f_dot


def rose_curve5(scaling):
    # https://www.desmos.com/calculator/rzpp5lviau
    f = lambda t: scaling * np.array(
        [np.cos(5 * t) * np.cos(t), np.cos(5 * t) * np.sin(t), 0.0]
    )
    f_dot = lambda t: scaling * np.array(
        [
            -np.cos(5 * t) * np.sin(t) - 5 * np.sin(5 * t) * np.cos(t),
            np.cos(5 * t) * np.cos(t) - 5 * np.sin(5 * t) * (np.sin(t)),
            0.0,
        ]
    )
    return f, f_dot


class CoordinatedMotionDemo:
    def __init__(self):
        self.controller_client = ControllerClient("coordinated_motion_controller")
        self.joint_controller_client = JointControllerClient(
            "position_trajectory_controller"
        )

        # self.path_viz = PathVisualization(
        #     0.007, ColorRGBA(244 / 255, 96 / 255, 54 / 255, 0.8), NS
        # )

        self.home = [0.0, 0.53, 0.47, 0.0, -1.0, 0.0]
        self.home = [0.484, 0.425, 0.661, 1.959, -1.77, -0.446]

    def run(self):
        self.motion_client.start_joint_control()
        self.motion_client.move_joint(self.home, 1.0)

        self.motion_client.start_base_frame_control()
        self.base_frame_hypotrochoid()

        # self.motion_client.start_coordinated_control()
        # self.coordinated_hypotrochoid()
        #
        # self.motion_client.start_base_frame_control()
        # self.base_frame_lemniscate()
        #
        # self.motion_client.start_coordinated_control()
        # self.coordinated_lemniscate()
        #
        # self.motion_client.start_base_frame_control()
        # self.base_frame_rose_curve3()
        #
        # self.motion_client.start_coordinated_control()
        # self.coordinated_rose_curve3()
        #
        # self.motion_client.start_base_frame_control()
        # self.base_frame_rose_curve5()
        #
        # self.motion_client.start_coordinated_control()
        # self.coordinated_rose_curve5()

        self.motion_client.start_joint_control()
        self.motion_client.move_joint(self.home, 1.0)

    def base_frame_hypotrochoid(self):
        scaling = 1 / 27
        offset = np.array([0.45, 0.0, 0.1])
        tt = np.linspace(0, 6 * np.pi, 10000)
        f, f_dot = hypotrochoid(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            NS + "_base_link",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def base_frame_lemniscate(self):
        scaling = 1 / 4
        offset = np.array([0.45, 0.0, 0.1])
        tt = np.linspace(0, 2 * np.pi, 10000)
        f, f_dot = lemniscate(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            NS + "_base_link",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def base_frame_rose_curve3(self):
        scaling = 1 / 4
        offset = np.array([0.45, 0.0, 0.1])
        tt = np.linspace(0, np.pi, 10000)
        f, f_dot = rose_curve3(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            NS + "_base_link",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def base_frame_rose_curve5(self):
        scaling = 1 / 4
        offset = np.array([0.45, 0.0, 0.1])
        tt = np.linspace(0, np.pi, 10000)
        f, f_dot = rose_curve5(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            NS + "_base_link",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def coordinated_hypotrochoid(self):
        scaling = 1 / 15
        offset = np.array([0.0, 0.0, 0.01])
        tt = np.linspace(np.pi, 7 * np.pi, 15000)
        f, f_dot = hypotrochoid(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(np.pi, 7 * np.pi, 500)],
            "positioner",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def coordinated_lemniscate(self):
        scaling = 1 / 3
        offset = np.array([0.0, 0.0, 0.0])
        tt = np.linspace(2 / 3 * np.pi, 8 / 3 * np.pi, 15000)
        f, f_dot = lemniscate(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            "positioner",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def coordinated_rose_curve3(self):
        scaling = 1 / 3
        offset = np.array([0.0, 0.0, 0.01])
        tt = np.linspace(1 / 3 * np.pi, 4 / 3 * np.pi, 20000)
        f, f_dot = rose_curve3(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, np.pi, 500)],
            "positioner",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()

    def coordinated_rose_curve5(self):
        scaling = 1 / 3
        offset = np.array([0.0, 0.0, 0.01])
        tt = np.linspace(1 / 5 * np.pi, 6 / 5 * np.pi, 20000)
        f, f_dot = rose_curve5(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, np.pi, 500)],
            "positioner",
        )

        rate = rospy.Rate(1000)
        setpoint = RobotSetpoint()
        setpoint.pose.aiming = Vector3(0.0, 0.0, 1.0)

        # travel to start
        pose = self.motion_client.get_pose()
        current_position = np.array([pose.position.x, pose.position.y, pose.position.z])
        init_path_p = f(tt[0]) + offset

        g, g_dot, dur = linear_path(current_position, init_path_p, LINEAR_VELOCITY)
        for t in np.linspace(0, 1, int(dur * 1000)):
            gt = g(t)
            g_dott = g_dot(t)
            setpoint.pose.position = Vector3(gt[0], gt[1], gt[2])
            setpoint.velocity = Vector3(g_dott[0], g_dott[1], g_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        # follow path
        for t in tt:
            ft = f(t) + offset
            f_dott = f_dot(t)

            setpoint.pose.position = Vector3(ft[0], ft[1], ft[2])
            setpoint.velocity = Vector3(f_dott[0], f_dott[1], f_dott[2])
            self.motion_client.publish_setpoint(setpoint)
            rate.sleep()

        self.path_viz.reset()


if __name__ == "__main__":
    rospy.init_node("coordinated_motion_client")

    try:
        demo = CoordinatedMotionDemo()
        demo.run()
    except rospy.ROSInterruptException:
        pass
