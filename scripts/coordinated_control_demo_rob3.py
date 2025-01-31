import numpy as np
import rospy

from taskspace_control_examples import ControlDemo
from taskspace_control_examples.trajectory import *

from hydra_control_sandbox.path import *


class CoordinatedControlDemo(ControlDemo):
    def __init__(self, setpoint_hz=1000):
        super(CoordinatedControlDemo, self).__init__(setpoint_hz)
        self.home = [0.484, 0.425, 0.661, 1.959, -1.77, -0.446]
        self.static_orient = np.quaternion(0.0, 0.3826834, 0.9238795, 0.0)

    def run(self):
        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

        self.start_taskspace_control()

        self.test_line()
        self.small_circle()
        self.small_hypotrochoid()
        self.circle()
        self.hypotrochoid()

        self.start_joint_control()
        self.joint_controller_client.move_joint(self.home, 1.0)

    def test_line(self):
        tf = 3
        p_start = np.array([0.0, 0.3, 0.1])
        p_end = np.array([-0.3, 0.0, 0.1])
        self.path_viz.visualize_path([p_start, p_end], "positioner")

        self.movel(p_start, self.static_orient, 3)
        self.execute_linear_path(
            p_start, p_end, self.static_orient, self.static_orient, tf
        )
        self.path_viz.reset()

    def small_circle(self):
        tf = 7
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = circular_traj(1 / 7, tf, phase=np.pi)

        offset = np.array([-0.25, 0.25, 0.005])
        ft, f_dott = f(tt) + offset, f_dot(tt)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, tf, 500)],
            "positioner",
        )

        self.movel(ft[0], self.static_orient, 2)
        self.execute_path(ft, f_dott, self.static_orient)
        self.path_viz.reset()

    def small_hypotrochoid(self):
        tf = 12
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = hypotrochoid_traj(3, 5, 4.5, tf, scaling=Order.THIRD)

        scaling = 1 / 28
        offset = np.array([-0.25, 0.25, 0.005])
        ft, f_dott = scaling * f(tt) + offset, scaling * f_dot(tt)

        self.path_viz.visualize_path(
            [scaling * f(t) + offset for t in np.linspace(0, tf, 500)],
            "positioner",
        )

        self.movel(ft[0], self.static_orient, 2)
        self.execute_path(ft, f_dott, self.static_orient)
        self.path_viz.reset()

    def circle(self):
        tf = 10.0
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = circular_traj(1 / 4, tf, phase=2 / 3 * np.pi)

        offset = np.array([0.0, 0.0, 0.005])
        ft, f_dott = f(tt) + offset, f_dot(tt)

        self.path_viz.visualize_path(
            [f(t) + offset for t in np.linspace(0, tf, 500)],
            "positioner",
        )

        self.movel(ft[0], self.static_orient, 2)
        self.execute_path(ft, f_dott, self.static_orient)
        self.path_viz.reset()

    def hypotrochoid(self):
        tf = 20
        tt = np.linspace(0, tf, int(self.hz * tf))
        f, f_dot = hypotrochoid_traj(
            3, 5, 4.5, tf, phase=5 * np.pi, scaling=Order.THIRD
        )

        scaling = 1 / 15
        offset = np.array([0.0, 0.0, 0.005])
        ft, f_dott = scaling * f(tt) + offset, scaling * f_dot(tt)

        self.path_viz.visualize_path(
            [scaling * f(t) + offset for t in np.linspace(0, tf, 500)],
            "positioner",
        )

        self.movel(ft[0], self.static_orient, 2)
        self.execute_path(ft, f_dott, self.static_orient)
        self.path_viz.reset()


if __name__ == "__main__":
    rospy.init_node("coordinated_control_client")

    try:
        demo = CoordinatedControlDemo()
        demo.run()
    except rospy.ROSInterruptException:
        pass
