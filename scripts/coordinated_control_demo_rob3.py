import numpy as np
import rospy

from hydra_control_sandbox import *
from coordinated_motion_examples.path import hypotrochoid

from hydra_control_sandbox.control_demo import ControlDemo
from hydra_control_sandbox.path import *

LINEAR_VELOCITY = 0.300


class CoordinatedControlDemo(ControlDemo):
    def __init__(self):
        super(CoordinatedControlDemo, self).__init__()
        self.home = [0.484, 0.425, 0.661, 1.959, -1.77, -0.446]

    def run(self):
        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

        self.start_coordinated_control()
        # self.small_hypotrochoid()
        # self.small_circle()
        self.hypotrochoid()
        # self.circle()

        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

    def small_hypotrochoid(self):
        scaling = 1 / 28
        offset = np.array([-0.25, 0.25, 0.005])
        tt = np.linspace(0, 6 * np.pi, 150000)
        f, f_dot = hypotrochoid(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            "positioner",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def small_circle(self):
        scaling = 1 / 7
        offset = np.array([-0.25, 0.25, 0.005])
        tt = np.linspace(0, 6 * np.pi, 10000)
        f, f_dot = circle(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            "positioner",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def hypotrochoid(self):
        scaling = 1 / 15
        offset = np.array([0.0, 0.0, 0.005])
        tt = np.linspace(5 * np.pi, 11 * np.pi, 20000)
        f, f_dot = hypotrochoid(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            "positioner",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def circle(self):
        scaling = 1 / 3
        offset = np.array([0.0, 0.0, 0.005])
        tt = np.linspace(2 * np.pi / 3, 8 * np.pi / 3, 20000)
        f, f_dot = circle(scaling)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, 6 * np.pi, 500)],
            "positioner",
        )

        self.execute_path(f, f_dot, offset, tt)
        self.path_viz.reset()

    def start_joint_control(self):
        self.controller_manager_client.switch_controller(
            [self.joint_controller_client.name], [self.controller_client.name]
        )

    def start_coordinated_control(self):
        self.controller_manager_client.switch_controller(
            [self.controller_client.name], [self.joint_controller_client.name]
        )


if __name__ == "__main__":
    rospy.init_node("coordinated_control_client")

    try:
        demo = CoordinatedControlDemo()
        demo.run()
    except rospy.ROSInterruptException:
        pass
