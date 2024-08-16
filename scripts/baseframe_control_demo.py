import numpy as np
import rospy

from geometry_msgs.msg import Point, Vector3, Quaternion
from coordinated_control_msgs.msg import AxiallySymmetricSetpoint

from coordinated_motion_examples.path import hypotrochoid
from hydra_control_sandbox import *
from hydra_control_sandbox.path import *


LINEAR_VELOCITY = 0.300


class BaseframeControlDemo(ControlDemo):
    def __init__(self):
        super(BaseframeControlDemo, self).__init__()
        self.home = [0.484, 0.425, 0.661, 1.959, -1.77, -0.446]

    def run(self):
        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

        self.start_taskspace_control()

        self.test_cube()
        self.base_frame_circle()
        self.base_frame_hypotrochoid()
        self.base_frame_lemniscate()
        self.base_frame_rose_curve3()
        self.base_frame_rose_curve5()

        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

    def test_cube(self):
        center = np.array([0.4, 0.0, 0.35])
        points = [
            center + np.array([0.0, 0.5, -0.25]),
            center + np.array([-1.0, 0.5, -0.25]),
            center + np.array([-1.0, 0.5, 0.5]),
            center + np.array([0.0, 0.5, 0.5]),
            center + np.array([0.0, -0.5, 0.5]),
            center + np.array([-1.0, -0.5, 0.5]),
            center + np.array([-1.0, -0.5, -0.25]),
            center + np.array([0.0, -0.5, -0.25]),
            center + np.array([0.0, 0.5, -0.25]),
        ]

        self.path_viz.visualize_path(points, f"{self.arm_id}_base_link")

        points.insert(0, center)
        for i in range(len(points) - 1):
            current = points[i]
            next = points[i + 1]
            self.execute_linear_path(current, next, LINEAR_VELOCITY)

        self.path_viz.reset()

    def base_frame_circle(self):
        scaling = 1 / 7
        offset = np.array([0.6, 0.0, -0.04])
        tt = np.linspace(0, 6 * np.pi, 10000)
        f, f_dot = circle(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            f"{self.arm_id}_base_link",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def base_frame_hypotrochoid(self):
        scaling = 1 / 28
        offset = np.array([0.6, 0.0, -0.03])
        tt = np.linspace(0, 6 * np.pi, 10000)
        f, f_dot = hypotrochoid(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            f"{self.arm_id}_base_link",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def base_frame_lemniscate(self):
        scaling = 1 / 4
        offset = np.array([0.6, 0.0, -0.03])
        tt = np.linspace(0, 2 * np.pi, 5000)
        f, f_dot = lemniscate(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            f"{self.arm_id}_base_link",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def base_frame_rose_curve3(self):
        scaling = 1 / 4
        offset = np.array([0.6, 0.0, -0.03])
        tt = np.linspace(0, np.pi, 7500)
        f, f_dot = rose_curve3(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            f"{self.arm_id}_base_link",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def base_frame_rose_curve5(self):
        scaling = 1 / 4
        offset = np.array([0.6, 0.0, -0.03])
        tt = np.linspace(0, np.pi, 7500)
        f, f_dot = rose_curve5(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 2 * np.pi, 500)],
            f"{self.arm_id}_base_link",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()


if __name__ == "__main__":
    rospy.init_node("base_frame_control_client")

    try:
        demo = BaseframeControlDemo()
        demo.run()
    except rospy.ROSInterruptException:
        pass
