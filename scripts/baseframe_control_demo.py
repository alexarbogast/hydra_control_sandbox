import numpy as np
import rospy

from geometry_msgs.msg import Quaternion

from taskspace_control_examples import ControlDemo
from taskspace_control_examples.trajectory import *

from hydra_control_sandbox.path import *


class BaseframeControlDemo(ControlDemo):
    def __init__(self, setpoint_hz=1000):
        super(BaseframeControlDemo, self).__init__(setpoint_hz)
        self.static_orient = Quaternion(0.7071, 0.7071, 0.0, 0.0)
        self.home = [0.484, 0.425, 0.661, 1.959, -1.77, -0.446]
        self.arm_id = rospy.get_param("~arm_id")

    def run(self):
        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

        self.start_taskspace_control()

        self.test_cube()
        self.base_frame_circle()
        self.base_frame_hypotrochoid()
        # self.base_frame_lemniscate()
        # self.base_frame_rose_curve3()
        # self.base_frame_rose_curve5()

        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

    def test_cube(self):
        center = np.array([0.4, 0.0, 0.35])
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, -0.25],
                [-1.0, 0.5, -0.25],
                [-1.0, 0.5, 0.5],
                [0.0, 0.5, 0.5],
                [0.0, -0.5, 0.5],
                [-1.0, -0.5, 0.5],
                [-1.0, -0.5, -0.25],
                [0.0, -0.5, -0.25],
                [0.0, 0.5, -0.25],
            ]
        )
        points += center
        self.path_viz.visualize_path(points[1:], f"{self.arm_id}_base_link")

        for i in range(len(points) - 1):
            current = points[i]
            next = points[i + 1]
            self.execute_linear_path(current, next, 2.0)

        self.path_viz.reset()

    def base_frame_circle(self):
        tf = 5
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = circular_traj(1 / 7, tf)

        offset = np.array([0.6, 0.0, -0.04])
        ft, f_dott = f(tt) + offset, f_dot(tt)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, tf, 500)],
            f"{self.arm_id}_base_link",
        )

        self.movel(ft[0], 2)
        self.execute_path(ft, f_dott)
        self.path_viz.reset()

    def base_frame_hypotrochoid(self):
        scale = 1 / 28
        tf = 10
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = hypotrochoid_traj(3, 5, 4.5, tf, scaling=Order.THIRD)

        offset = np.array([0.6, 0.0, -0.03])
        ft, f_dott = scale * f(tt) + offset, scale * f_dot(tt)

        self.path_viz.visualize_path(
            [scale * f(t) + offset for t in np.linspace(0, tf, 500)],
            f"{self.arm_id}_base_link",
        )

        self.movel(ft[0], 1)
        self.execute_path(ft, f_dott)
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
