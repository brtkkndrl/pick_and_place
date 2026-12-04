import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import mink

import cv2

class BinTaskModel:
    def cube_spots():
        """Create spawning positions for cubes."""
        spots = []
        for x in range(4):
            for y in range(4):
                min_pos = [0.35,-0.2]
                step = [0.12, 0.12]
                x_pos = min_pos[0]+step[0]*x
                y_pos = min_pos[1]+step[1]*y
                spots.append([x_pos, y_pos, 0.25])
        return spots

    def add_bin(spec, name, pos, inner=(0.3, 0.3), height=0.2, wall=0.01,
                rgba=(0.2, 0.2, 0.2, 1)):
        """Create a bin object."""

        bin_body = spec.worldbody.add_body(name=name, pos=pos)
        ix, iy = inner[0] / 2, inner[1] / 2
        h = height / 2
        box = mujoco.mjtGeom.mjGEOM_BOX

        # floor
        bin_body.add_geom(name=f"{name}_floor", type=box,
                        size=[ix + wall, iy + wall, wall / 2],
                        pos=[0, 0, wall / 2], rgba=rgba)
        # walls x
        for sx in (1, -1):
            bin_body.add_geom(name=f"{name}_wall_x{'p' if sx > 0 else 'n'}", type=box,
                            size=[wall / 2, iy + wall, h],
                            pos=[sx * (ix + wall / 2), 0, h], rgba=rgba)
        # walls y
        for sy in (1, -1):
            bin_body.add_geom(name=f"{name}_wall_y{'p' if sy > 0 else 'n'}", type=box,
                            size=[ix, wall / 2, h],
                            pos=[0, sy * (iy + wall / 2), h], rgba=rgba)
        return bin_body

    def build_model(random_rotation = True, extra_friction = False):
        """Build spec, compile and return model."""
        SCENE = Path(__file__).resolve().parents[2] / "assets/mujoco_menagerie/franka_emika_panda/scene.xml"
        spec = mujoco.MjSpec.from_file(str(SCENE))

        # Cubes
        CUBE_COUNT = 7
        possible_spots = BinTaskModel.cube_spots()
        chosen_spots = np.random.permutation(possible_spots)[:CUBE_COUNT]
        for i, spot in enumerate(chosen_spots):
            cube = spec.worldbody.add_body(name=f"cube_{i}", pos=spot)
            if random_rotation:
                cube.alt.type = mujoco.mjtOrientation.mjORIENTATION_EULER
                cube.alt.euler = [0, 0, np.random.uniform(0, 90)]
            cube.add_freejoint()
            cube.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.025, 0.025, 0.025],
                rgba=[1, 0, 0, 1],
                mass=0.05,
                friction=[1.5, 0.01, 0.0001],  
                condim=4,                    
            )

        # Camera
        spec.worldbody.add_camera(name="camera_front", pos=[1.4, 0.2, 1.0],
                                xyaxes=[0, 1, 0, -0.8, 0, 1])


        # Table
        table = spec.worldbody.add_body(name="table", pos=[0.5, 0, 0.1])
        table.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.3, 0.3, 0.1],
            rgba=[0.4, 0.4, 0.4, 1],
        )

        # Bin
        BinTaskModel.add_bin(spec, "bin", [0.4, 0.6, 0.0])

        if extra_friction:
            spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            spec.option.impratio = 2

        return spec.compile()

class BinTaskController:
    MAX_JOINT_VEL = 0.5 # rad per second
    GRIPPER_CHANGE_TIME = 0.5 # time to close/open gripper

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.configuration = mink.Configuration(model)

        self.ee_task = mink.FrameTask(
            frame_name="hand",
            frame_type="body",
            position_cost=1.0,
            orientation_cost=1.0,
        )
        posture_task = mink.PostureTask(model, cost=1e-2)
        self.tasks = [self.ee_task, posture_task]
        self.limits = [mink.ConfigurationLimit(model)]

        # Start from home
        mujoco.mj_resetDataKeyframe(model, data, 0)
        self.configuration.update(data.qpos)
        posture_task.set_target_from_configuration(self.configuration)

        self.sim_time = 0

        self.state = "idle"
        self.q_idle = data.qpos[:7].copy()
        self.gripper_idle = 255 # Open by default
        self.movement_segment = None
        self.q_goal_path = []

    def solve_ik(self, target, iters=200, pos_tol=1e-4, rot_tol=1e-3):
        """Solve inverse kinematics for gripper. Returns configuration."""
        self.ee_task.set_target(target)
        ik_dt = 0.01
        for _ in range(iters):
            err = self.ee_task.compute_error(self.configuration)
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                break
            vel = mink.solve_ik(self.configuration, self.tasks, ik_dt, solver="daqp", limits=self.limits)
            self.configuration.integrate_inplace(vel, ik_dt)
        return self.configuration.q[:7].copy()

    def create_movement_segment(self, q_end, gripper_cmd):
        """Create a movement segment, with start and end configurations, start time, and movement time."""
        q_start = self.data.qpos[:7].copy()
        q_path = q_end - q_start
        movement_time = np.max(np.abs(q_path)) / BinTaskController.MAX_JOINT_VEL
        movement_time = max(movement_time, 1e-3)

        if gripper_cmd != self.gripper_idle: # gripper changes
            movement_time = max(BinTaskController.GRIPPER_CHANGE_TIME, movement_time)

        return{
            "q_start": q_start,
            "q_path": q_path,
            "move_time": movement_time,
            "start_time": self.sim_time,
            "gripper_cmd": gripper_cmd
            }

    def compute_cube_movements(self, cube_pos, cube_z_rot):
        """Compute all necessary movement task to pick up a cube and place it in the bin."""
        GRIPPER_DOWN = mink.SO3.from_rpy_radians(np.pi, 0.0, 0.0)
        # Align for smaller rotation
        grab_z_rot = (cube_z_rot + np.pi / 4) % (np.pi / 2) - np.pi / 4
        GRIPPER_CUBE_ROT = mink.SO3.from_rpy_radians(np.pi, 0.0, grab_z_rot)

        hover_pos = np.array(cube_pos) + (0,0,0.2)
        grab_pos = np.array(cube_pos) + (0,0,0.1)
        table_transport_pos = np.array([0.5, 0, 0.5])

        bin_pos = np.array(self.data.body(f"bin").xpos)
        bin_transport_pos =  + np.array([bin_pos[0]+np.random.uniform(-0.05, 0.05),
                                        bin_pos[1]+np.random.uniform(-0.05, 0.05),
                                        0.5])

        target_hover = mink.SE3.from_rotation_and_translation(GRIPPER_DOWN, hover_pos)
        target_hover_rot = mink.SE3.from_rotation_and_translation(GRIPPER_CUBE_ROT, hover_pos)
        target_grab = mink.SE3.from_rotation_and_translation(GRIPPER_CUBE_ROT, grab_pos)
        target_table_transport = mink.SE3.from_rotation_and_translation(GRIPPER_DOWN, table_transport_pos)
        target_bin_transport = mink.SE3.from_rotation_and_translation(GRIPPER_DOWN, bin_transport_pos)

        # over open
        self.q_goal_path.append({"q": self.solve_ik(target_hover), "gripper": 255})
        # over open rot
        self.q_goal_path.append({"q": self.solve_ik(target_hover_rot), "gripper": 255})
        # down open rot
        self.q_goal_path.append({"q": self.solve_ik(target_grab), "gripper": 255})
        # down closed rot
        self.q_goal_path.append({"q": self.solve_ik(target_grab), "gripper": 0})
        # over closed rot
        self.q_goal_path.append({"q": self.solve_ik(target_hover_rot), "gripper": 0})
        # over closed
        self.q_goal_path.append({"q": self.solve_ik(target_hover), "gripper": 0})
        # table closed
        self.q_goal_path.append({"q": self.solve_ik(target_table_transport), "gripper": 0})
        # bin closed
        self.q_goal_path.append({"q": self.solve_ik(target_bin_transport), "gripper": 0})
        # bin open
        self.q_goal_path.append({"q": self.solve_ik(target_bin_transport), "gripper": 255})
        # table open
        self.q_goal_path.append({"q": self.solve_ik(target_table_transport), "gripper": 255})

    def update(self, sim_time):
        """Updates internal variables and state machine."""
        self.sim_time = sim_time

        if self.state == "idle":
            cubes = [self.model.body(i).name for i in range(self.model.nbody)]
            cubes = [cube for cube in cubes if cube.startswith("cube_")]

            for cube in cubes:
                cube_obj = self.data.body(cube)
                R = cube_obj.xmat.reshape(3, 3)
                z_rot = np.arctan2(R[1, 0], R[0, 0])
                self.compute_cube_movements(cube_pos=cube_obj.xpos, cube_z_rot=z_rot)

            self.state = "grasping"
        elif len(self.q_goal_path) > 0 and self.movement_segment is None:
            goal = self.q_goal_path.pop(0)
            self.movement_segment = self.create_movement_segment(goal["q"], goal["gripper"])

        if self.movement_segment is not None:
            ms = self.movement_segment
            if self.sim_time - ms["start_time"] > ms["move_time"] + 0.05: # segment ended
                self.q_idle = self.data.qpos[:7].copy()
                self.gripper_idle = ms["gripper_cmd"]
                self.movement_segment = None

    def get_ctrl(self):
        """Get control commands."""
        if self.movement_segment is None:
            q_cmd = self.q_idle
            gripper_cmd = 0
        else:
            ms = self.movement_segment
            t = min((self.sim_time-ms["start_time"])/ms["move_time"], 1.0)
            q_cmd = ms["q_start"] + ms["q_path"]*t
            gripper_cmd = self.gripper_idle + (ms["gripper_cmd"]-self.gripper_idle)*t

        return np.concatenate([q_cmd, [gripper_cmd]])

def main():
    model = BinTaskModel.build_model()
    data = mujoco.MjData(model)

    controller = BinTaskController(model, data)

    start_wall = time.time()
    start_sim = data.time

    renderer = mujoco.Renderer(model, height=480, width=640)

    CAMERA_FPS = 60
    next_camera_wall = 0.0

    CONTROLLER_FPS = 120
    next_controller_wall = 0.0

    RENDER_CAMERA = True

    start_wall = time.time()
    start_sim = data.time

    with mujoco.viewer.launch_passive(model, data) as viewer:
        data.ctrl[:] = controller.get_ctrl()
        while viewer.is_running():
            # physics
            while data.time - start_sim < time.time() - start_wall:
                mujoco.mj_step(model, data)
            
            # --- main viewer: once per outer loop ---
            viewer.sync()

            # controller
            wall = time.time() - start_wall
            if wall >= next_controller_wall:
                next_controller_wall = wall + 1.0 / CONTROLLER_FPS
                sim_time = data.time - start_sim
                controller.update(sim_time)
                data.ctrl[:] = controller.get_ctrl()

            # camera
            wall = time.time() - start_wall
            if wall >= next_camera_wall:
                next_camera_wall = wall + 1.0 / CAMERA_FPS
                renderer.update_scene(data, camera="camera_front")
                rgb = renderer.render()
                if RENDER_CAMERA:
                    cv2.imshow("camera_front", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(1)          

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()