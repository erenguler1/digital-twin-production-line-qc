# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
###########################################################################
# Example Defect-Only Sorting with Moving Conveyor & Distant 3D Scanner Gate
#
# Bu kod, paylaştığınız `example_ik_cube_stacking (3).py` dosyasındaki
# robot kol hızını, PD kazançlarını ve sarsıntısız IK görev yapısını
# BİREBİR korur; üzerine yalnızca şunları ekler:
# 1. Robot koldan 52 cm uzakta (Y = +0.02 m) görsel 3B Tarama Kapısı.
# 2. Ürünlerin konveyöre nötr gri/beyaz ([0.85, 0.85, 0.85]) girmesi.
# 3. Tarama kapısından geçtikleri anda canlı 3B analizle Yeşil (Sağlam),
#    Kırmızı (Bombaj) veya Turuncu (Ezilme) renge dönüşmesi.
#
# Terminal komutu:
#   python example_ik_cube_stacking.py --world-count 1
###########################################################################

import enum
import sys
import time
import numpy as np
import warp as wp

import newton
import newton.examples
import newton.ik as ik

try:
    from defect_detector_3d import DigitalTwin3DInspector, print_inspection_report
except ImportError:
    DigitalTwin3DInspector = globals().get("DigitalTwin3DInspector", None)
    print_inspection_report = globals().get("print_inspection_report", None)


class TaskType(enum.IntEnum):
    APPROACH = 0
    REFINE_APPROACH = 1
    GRASP = 2
    LIFT = 3
    MOVE_TO_DROP_OFF = 4
    REFINE_DROP_OFF = 5
    RELEASE = 6
    RETRACT = 7
    HOME = 8


@wp.kernel(enable_backward=False)
def update_conveyor_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    product_defective_flags: wp.array[wp.int32],
    task_schedule: wp.array[wp.int32],
    task_object: wp.array[int],
    task_idx: wp.array[int],
    robot_body_count: int,
    num_bodies_per_world: int,
    robot_q_count: int,
    robot_qd_count: int,
    num_q_per_world: int,
    num_qd_per_world: int,
    cube_count: int,
    slat_count: int,
    conveyor_speed: float,
    pickup_stop_y: float,
    belt_center_x: float,
    belt_top_z: float,
    belt_y_min: float,
    belt_y_max: float,
    ok_exit_y: float,
    cube_size: float,
    conveyor_dt: float,
):
    tid = wp.tid()
    idx = task_idx[tid]
    current_task = task_schedule[idx]
    active_obj_body = task_object[idx]

    # 1. Konveyör üzerindeki görsel ruloları/şeritleri (slats) sürekli hareket ettir
    belt_span = belt_y_max - belt_y_min
    for s in range(slat_count):
        k = cube_count + s
        slat_body_id = tid * num_bodies_per_world + robot_body_count + k
        slat_q_base = tid * num_q_per_world + robot_q_count + k * 7
        slat_qd_base = tid * num_qd_per_world + robot_qd_count + k * 6

        tf_s = body_q[slat_body_id]
        pos_s = wp.transform_get_translation(tf_s)
        new_slat_y = pos_s[1] - conveyor_speed * conveyor_dt
        if new_slat_y < belt_y_min:
            new_slat_y += belt_span

        slat_pos = wp.vec3(belt_center_x, new_slat_y, belt_top_z + 0.001)
        slat_rot = wp.quat_identity()
        body_q[slat_body_id] = wp.transform(slat_pos, slat_rot)
        body_qd[slat_body_id] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        joint_q[slat_q_base + 0] = slat_pos[0]
        joint_q[slat_q_base + 1] = slat_pos[1]
        joint_q[slat_q_base + 2] = slat_pos[2]
        joint_q[slat_q_base + 3] = 0.0
        joint_q[slat_q_base + 4] = 0.0
        joint_q[slat_q_base + 5] = 0.0
        joint_q[slat_q_base + 6] = 1.0
        for d in range(6):
            joint_qd[slat_qd_base + d] = 0.0

    # 2. Konveyör üzerindeki ürünleri ilerlet:
    # - Sağlam ürünler (is_defective == 0) hiç durmadan konveyör sonundaki yeşil çıkışa (ok_exit_y) gider.
    # - Hatalı ürünler (is_defective == 1) robotun kavrama noktasında (pickup_stop_y) durur ve robotça alınır.
    min_spacing = 0.095
    for i in range(cube_count):
        body_local = robot_body_count + i
        obj_body_id = tid * num_bodies_per_world + body_local
        q_base = tid * num_q_per_world + robot_q_count + i * 7
        qd_base = tid * num_qd_per_world + robot_qd_count + i * 6

        tf = body_q[obj_body_id]
        pos = wp.transform_get_translation(tf)
        rot = wp.transform_get_rotation(tf)

        on_belt_x = wp.abs(pos[0] - belt_center_x) < 0.07
        on_belt_z = pos[2] < (belt_top_z + 0.5 * cube_size + 0.025)

        being_grasped = (
            body_local == active_obj_body
            and current_task >= TaskType.REFINE_APPROACH.value
            and current_task <= TaskType.RELEASE.value
            and wp.abs(pos[1] - pickup_stop_y) < 0.015
        )

        if on_belt_x and on_belt_z and (not being_grasped):
            is_defective = product_defective_flags[i]

            target_min_y = ok_exit_y
            if is_defective == 1:
                target_min_y = pickup_stop_y

            for j in range(i):
                prev_body_id = tid * num_bodies_per_world + robot_body_count + j
                prev_pos = wp.transform_get_translation(body_q[prev_body_id])
                prev_on_belt_x = wp.abs(prev_pos[0] - belt_center_x) < 0.07
                prev_on_belt_z = prev_pos[2] < (belt_top_z + 0.5 * cube_size + 0.025)
                if prev_on_belt_x and prev_on_belt_z and prev_pos[1] < pos[1]:
                    target_min_y = wp.max(target_min_y, prev_pos[1] + min_spacing)

            if pos[1] > target_min_y:
                new_y = wp.max(target_min_y, pos[1] - conveyor_speed * conveyor_dt)
                new_pos = wp.vec3(belt_center_x, new_y, belt_top_z + 0.5 * cube_size)
                body_q[obj_body_id] = wp.transform(new_pos, rot)
                body_qd[obj_body_id] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

                joint_q[q_base + 0] = new_pos[0]
                joint_q[q_base + 1] = new_pos[1]
                joint_q[q_base + 2] = new_pos[2]
                for d in range(6):
                    joint_qd[qd_base + d] = 0.0


@wp.kernel(enable_backward=False)
def set_target_pose_kernel(
    task_schedule: wp.array[wp.int32],
    task_time_soft_limits: wp.array[float],
    task_object: wp.array[int],
    task_defect_slot: wp.array[int],
    task_idx: wp.array[int],
    task_time_elapsed: wp.array[float],
    task_dt: float,
    task_offset_approach: wp.vec3,
    task_offset_lift: wp.vec3,
    task_offset_retract: wp.vec3,
    drop_off_defect_pos: wp.vec3,
    pickup_gate_pos: wp.vec3,
    cube_size: float,
    home_pos: wp.vec3,
    task_init_body_q: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    ee_index: int,
    num_bodies_per_world: int,
    # outputs
    ee_pos_target: wp.array[wp.vec3],
    ee_pos_target_interpolated: wp.array[wp.vec3],
    ee_rot_target: wp.array[wp.vec4],
    ee_rot_target_interpolated: wp.array[wp.vec4],
    gripper_target: wp.array2d[wp.float32],
):
    tid = wp.tid()

    idx = task_idx[tid]
    task = task_schedule[idx]
    task_time_soft_limit = task_time_soft_limits[idx]
    cube_body_index = task_object[idx]
    defect_slot = task_defect_slot[idx]

    task_time_elapsed[tid] += task_dt

    t = wp.min(1.0, task_time_elapsed[tid] / task_time_soft_limit)

    ee_body_id = tid * num_bodies_per_world + ee_index
    ee_pos_prev = wp.transform_get_translation(task_init_body_q[ee_body_id])
    ee_quat_prev = wp.transform_get_rotation(task_init_body_q[ee_body_id])
    ee_quat_target = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)

    obj_body_id = tid * num_bodies_per_world + cube_body_index
    obj_pos_current = wp.transform_get_translation(body_q[obj_body_id])
    obj_quat_current = wp.transform_get_rotation(body_q[obj_body_id])

    # Sadece hatalı ürünler ayrıştırıldığı için tüm hedefler sol Iskarta (Defolu) bölgesine istiflenir
    stack_offset = wp.float(defect_slot) * cube_size * wp.vec3(0.0, 0.0, 1.0)
    active_drop_pos = drop_off_defect_pos + stack_offset

    t_gripper = 0.0

    if task == TaskType.APPROACH.value:
        # Robot kol kavrama kapısının (pickup_gate_pos) üzerinde hazır bekler
        ee_pos_target[tid] = pickup_gate_pos + task_offset_approach
        ee_quat_target = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi) * wp.quat_inverse(obj_quat_current)
    elif task == TaskType.REFINE_APPROACH.value:
        ee_pos_target[tid] = obj_pos_current
        ee_quat_target = ee_quat_prev
    elif task == TaskType.GRASP.value:
        ee_pos_target[tid] = ee_pos_prev
        ee_quat_target = ee_quat_prev
        t_gripper = t
    elif task == TaskType.LIFT.value:
        ee_pos_target[tid] = ee_pos_prev + task_offset_lift
        ee_quat_target = ee_quat_prev
        t_gripper = 1.0
    elif task == TaskType.MOVE_TO_DROP_OFF.value:
        ee_pos_target[tid] = active_drop_pos + task_offset_approach
        t_gripper = 1.0
    elif task == TaskType.REFINE_DROP_OFF.value:
        ee_pos_target[tid] = active_drop_pos
        t_gripper = 1.0
    elif task == TaskType.RELEASE.value:
        ee_pos_target[tid] = active_drop_pos
        t_gripper = 1.0 - t
    elif task == TaskType.RETRACT.value:
        ee_pos_target[tid] = active_drop_pos + task_offset_retract
    elif task == TaskType.HOME.value:
        ee_pos_target[tid] = home_pos
    else:
        ee_pos_target[tid] = home_pos

    ee_pos_target_interpolated[tid] = ee_pos_prev * (1.0 - t) + ee_pos_target[tid] * t
    ee_quat_interpolated = wp.quat_slerp(ee_quat_prev, ee_quat_target, t)
    ee_rot_target[tid] = ee_quat_target[:4]
    ee_rot_target_interpolated[tid] = ee_quat_interpolated[:4]

    gripper_pos = 0.06 * (1.0 - t_gripper)
    gripper_target[tid, 0] = gripper_pos
    gripper_target[tid, 1] = gripper_pos


@wp.kernel(enable_backward=False)
def advance_task_kernel(
    task_schedule: wp.array[wp.int32],
    task_object: wp.array[int],
    task_time_soft_limits: wp.array[float],
    ee_pos_target: wp.array[wp.vec3],
    ee_rot_target: wp.array[wp.vec4],
    body_q: wp.array[wp.transform],
    pickup_stop_y: float,
    num_bodies_per_world: int,
    ee_index: int,
    # outputs
    task_idx: wp.array[int],
    task_time_elapsed: wp.array[float],
    task_init_body_q: wp.array[wp.transform],
):
    tid = wp.tid()
    idx = task_idx[tid]
    task = task_schedule[idx]
    task_time_soft_limit = task_time_soft_limits[idx]

    ee_body_id = tid * num_bodies_per_world + ee_index
    ee_pos_current = wp.transform_get_translation(body_q[ee_body_id])
    ee_quat_current = wp.transform_get_rotation(body_q[ee_body_id])

    pos_err = wp.length(ee_pos_target[tid] - ee_pos_current)
    ee_quat_target = wp.quaternion(ee_rot_target[tid][:3], ee_rot_target[tid][3])
    quat_rel = ee_quat_current * wp.quat_inverse(ee_quat_target)
    rot_err = wp.abs(wp.degrees(2.0 * wp.atan2(wp.length(quat_rel[:3]), quat_rel[3])))

    # APPROACH aşamasındaysa, hatalı ürünün konveyörle kavrama noktasına (pickup_stop_y) ulaşmasını bekle
    obj_body_id = tid * num_bodies_per_world + task_object[idx]
    obj_pos_current = wp.transform_get_translation(body_q[obj_body_id])
    object_ready_at_gate = True
    if task == TaskType.APPROACH.value:
        object_ready_at_gate = wp.abs(obj_pos_current[1] - pickup_stop_y) < 0.008

    if (
        task_time_elapsed[tid] >= task_time_soft_limit
        and pos_err < 0.005
        and rot_err < 2.5
        and object_ready_at_gate
        and task_idx[tid] < wp.len(task_time_soft_limits) - 1
    ):
        task_idx[tid] += 1
        task_time_elapsed[tid] = 0.0

        body_id_start = tid * num_bodies_per_world
        for i in range(num_bodies_per_world):
            body_id = body_id_start + i
            task_init_body_q[body_id] = body_q[body_id]


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.collide_substeps = False

        self.world_count = args.world_count
        self.headless = args.headless
        self.verbose = args.verbose
        self.ok_mesh_path = getattr(args, "ok_mesh", "")
        self.defect_mesh_path = getattr(args, "defect_mesh", "")
        self.conveyor_speed = getattr(args, "conveyor_speed", 0.18)
        self.task_time = getattr(args, "task_time", 0.35)
        self.grasp_time = getattr(args, "grasp_time", 0.35)

        self.viewer = viewer
        self.viewer.picking_enabled = False

        self.cube_size = 0.05
        self.incoming_product_batch = ["ok", "swelling", "ok", "dent", "ok"]
        self.cube_count = len(self.incoming_product_batch)
        self.slat_count = 15

        self.scanned_flags = [False] * self.cube_count
        self.product_shape_indices: list[int] = []

        if DigitalTwin3DInspector is not None:
            self.inspector_3d = DigitalTwin3DInspector(
                box_half_extents=(0.5 * self.cube_size, 0.5 * self.cube_size, 0.5 * self.cube_size)
            )
            self.defect_labels_np, self.inspection_results = self.inspector_3d.inspect_batch(
                self.incoming_product_batch
            )
        else:
            self.inspector_3d = None
            self.defect_labels_np = np.array([0, 1, 0, 1, 0], dtype=np.int32)

        self.product_defective_flags = wp.array(self.defect_labels_np, dtype=wp.int32)

        self.table_height = 0.1
        # Robot ve kavrama referans merkezi example_ik_cube_stacking (3).py ile birebir aynı: (0.0, -0.5, 0.1)
        self.table_pos = wp.vec3(0.0, -0.5, 0.5 * self.table_height)
        self.table_top_center = self.table_pos + wp.vec3(0.0, 0.0, 0.5 * self.table_height)
        self.robot_base_pos = self.table_top_center + wp.vec3(-0.5, 0.0, 0.0)

        # Konveyör giriş yönünde (+Y) uzatıldı ve 3B Tarama Kapısı koldan 52 cm uzağa (Y = +0.02) konuldu
        self.belt_center_x = float(self.table_top_center[0])
        self.belt_top_z = float(self.table_top_center[2])
        self.belt_y_min = -1.02                                   # Sağlam çıkış ucu
        self.belt_y_max = 0.66                                    # Uzatılmış konveyör giriş ucu
        self.scanner_y = 0.02                                     # Mavi 3B Tarama Kapısı Y konumu (koldan 52 cm uzakta)
        self.pickup_stop_y = float(self.table_top_center[1])      # -0.50 (Robot kavrama noktası)
        self.ok_exit_y = self.belt_y_min + 0.06                   # -0.96 (Sağlam ürünlerin dizileceği uç)

        self.pickup_gate_pos = wp.vec3(
            self.belt_center_x,
            self.pickup_stop_y,
            self.belt_top_z + 0.5 * self.cube_size,
        )

        self.task_offset_approach = wp.vec3(0.0, 0.0, 1.3 * self.cube_size)
        self.task_offset_lift = wp.vec3(0.0, 0.0, 4.0 * self.cube_size)
        self.task_offset_retract = wp.vec3(0.0, 0.0, 2.5 * self.cube_size)

        # Hatalı (Defolu) ürünlerin bırakılacağı sol kırmızı ıskarta bölgesi (-X)
        self.drop_off_defect_pos = self.table_top_center + wp.vec3(-0.22, -0.18, 0.5 * self.cube_size)

        self.use_mujoco_contacts = getattr(args, "use_mujoco_contacts", False)
        franka_with_table = self.build_franka_with_table()
        scene = self.build_scene(franka_with_table)

        self.robot_body_count = franka_with_table.body_count
        self.model_single = franka_with_table.finalize()
        self.model = scene.finalize()
        self.num_bodies_per_world = self.model.body_count // self.world_count

        self.robot_q_count = self.model_single.joint_coord_count
        self.robot_qd_count = self.model_single.joint_dof_count
        self.num_q_per_world = self.model.joint_coord_count // self.world_count
        self.num_qd_per_world = self.model.joint_dof_count // self.world_count

        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            solver="newton",
            integrator="implicitfast",
            iterations=20,
            ls_iterations=100,
            nconmax=1000,
            njmax=2000,
            cone="elliptic",
            impratio=1000.0,
            use_mujoco_contacts=self.use_mujoco_contacts,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.joint_target_shape = self.control.joint_target_q.reshape((self.world_count, -1)).shape

        wp.copy(self.control.joint_target_q, self.model.joint_q)

        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.setup_ik()
        self.setup_tasks()

        if self.headless:
            self.viewer = newton.viewer.ViewerNull()
        self.viewer.set_model(self.model)
        if hasattr(self.viewer, "renderer"):
            self.viewer.set_world_offsets(wp.vec3(1.5, 1.5, 0.0))

        self.capture()
        self.episode_steps = 0

        print("\n" + "=" * 78)
        print("CANLI 3B TARAMA KAPISI AKTIF (Sensör Konumu Y = +{:.2f} m, Koldan 52 cm Uzakta)".format(self.scanner_y))
        print("Gri gelen ürünler kapıdan geçtikçe Yeşil (Sağlam), Kırmızı (Bombaj), Turuncu (Ezilme) olur.")
        print("=" * 78)

    def capture(self):
        self.capture_sim()
        self.capture_ik()

    def capture_sim(self):
        self.graph = None
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def capture_ik(self):
        self.graph_ik = None
        with wp.ScopedCapture() as capture:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)
        self.graph_ik = capture.graph

    def simulate(self):
        if not self.collide_substeps:
            self.collision_pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            if self.collide_substeps:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _run_live_scanner_gate(self):
        """
        Gri gelen ürünler `scanner_y` (Mavi 3B Tarama Kapısı) altından geçtiği anda
        3B tarama raporunu basar ve küpün rengini Yeşil / Kırmızı / Turuncu yapar.
        """
        if all(self.scanned_flags):
            return

        prod_positions = self.state_0.body_q.numpy()[
            self.robot_body_count : self.robot_body_count + self.cube_count, :3
        ]

        for i in range(self.cube_count):
            if self.scanned_flags[i]:
                continue

            if float(prod_positions[i, 1]) <= self.scanner_y:
                self.scanned_flags[i] = True
                mode = self.incoming_product_batch[i]

                if self.inspector_3d is not None:
                    res = self.inspection_results[i]
                    if res.is_defective == 0:
                        new_color = (0.18, 0.85, 0.28)   # Yeşil: Sağlam
                    elif "BOMBAJ" in res.defect_type:
                        new_color = (0.92, 0.15, 0.15)   # Kırmızı: Bombaj (Şişme)
                    else:
                        new_color = (0.96, 0.50, 0.08)   # Turuncu: Ezilme (Göçük)

                    print(
                        f"[CANLI TARAMA @ t={self.sim_time:5.2f}s] Ürün {i} ({res.name:<15}) -> "
                        f"{res.defect_type:<15} | Bombaj: {res.max_swelling_mm:4.2f}mm | "
                        f"Ezilme: {res.max_dent_mm:4.2f}mm | "
                        f"Karar: {'DEFOLU (Kırmızı/Turuncu) -> Ayrılacak' if res.is_defective else 'SAĞLAM (Yeşil) -> Transit'}"
                    )
                else:
                    if mode == "ok":
                        new_color = (0.18, 0.85, 0.28)
                    elif mode == "swelling":
                        new_color = (0.92, 0.15, 0.15)
                    else:
                        new_color = (0.96, 0.50, 0.08)

                if hasattr(self.model, "shape_color") and i < len(self.product_shape_indices):
                    s_idx = self.product_shape_indices[i]
                    self.model.shape_color[s_idx : s_idx + 1].fill_(wp.vec3(*new_color))

    def step(self):
        if self.episode_steps == 1:
            self.start_time = time.perf_counter()

        # Konveyör bandını (görsel şeritler + ürünler) ilerlet
        if self.conveyor_speed > 0.0:
            wp.launch(
                update_conveyor_kernel,
                dim=self.world_count,
                inputs=[
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.joint_q,
                    self.state_0.joint_qd,
                    self.product_defective_flags,
                    self.task_schedule,
                    self.task_object,
                    self.task_idx,
                    self.robot_body_count,
                    self.num_bodies_per_world,
                    self.robot_q_count,
                    self.robot_qd_count,
                    self.num_q_per_world,
                    self.num_qd_per_world,
                    self.cube_count,
                    self.slat_count,
                    self.conveyor_speed,
                    self.pickup_stop_y,
                    self.belt_center_x,
                    self.belt_top_z,
                    self.belt_y_min,
                    self.belt_y_max,
                    self.ok_exit_y,
                    self.cube_size,
                    self.frame_dt,
                ],
            )

        # Ürünler Tarama Kapısından geçerken canlı renklendir
        self._run_live_scanner_gate()

        self.set_joint_targets()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        if self.episode_steps > 1:
            self.sim_time += self.frame_dt

        tock = time.perf_counter()
        if self.verbose and self.episode_steps > 0:
            print(f"Step {self.episode_steps} time: {tock - self.start_time:.2f}, sim time: {self.sim_time:.2f}")
            print(f"RT factor: {self.world_count * self.sim_time / (tock - self.start_time):.2f}")
            print("_" * 100)

        self.episode_steps += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def build_franka_with_table(self):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform(
                self.robot_base_pos,
                wp.quat_identity(),
            ),
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
        )
        builder.joint_q[:9] = [
            -3.6802115e-03,
            2.3901723e-02,
            3.6804110e-03,
            -2.3683236e00,
            -1.2918962e-04,
            2.3922248e00,
            7.8549200e-01,
            0.05,
            0.05,
        ]
        builder.joint_target_q[:9] = [
            -3.6802115e-03,
            2.3901723e-02,
            3.6804110e-03,
            -2.3683236e00,
            -1.2918962e-04,
            2.3922248e00,
            7.8549200e-01,
            1.0,
            1.0,
        ]
        # example_ik_cube_stacking (3).py içindeki orijinal PD kazançları (birebir korundu)
        builder.joint_target_ke[:9] = [6500, 6500, 5000, 5000, 3000, 3000, 3000, 150, 150]
        builder.joint_target_kd[:9] = [450, 450, 350, 350, 200, 200, 200, 10, 10]
        builder.joint_effort_limit[:9] = [87, 87, 87, 87, 12, 12, 12, 100, 100]
        builder.joint_armature[:9] = [0.3] * 4 + [0.11] * 3 + [0.15] * 2

        gravcomp_attr = builder.custom_attributes["mujoco:jnt_actgravcomp"]
        if gravcomp_attr.values is None:
            gravcomp_attr.values = {}
        for dof_idx in range(7):
            gravcomp_attr.values[dof_idx] = True

        gravcomp_body = builder.custom_attributes["mujoco:gravcomp"]
        if gravcomp_body.values is None:
            gravcomp_body.values = {}
        for body_idx in range(2, 14):
            gravcomp_body.values[body_idx] = 1.0

        shape_cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, density=1000.0)
        shape_cfg.ke = 5.0e4
        shape_cfg.kd = 5.0e2
        shape_cfg.kf = 1.0e3
        shape_cfg.mu = 0.75

        # 1. Ana Hareketli Konveyör Bandı Gövdesi (Giriş yönünde uzatılmış, Koyu Antrasit)
        belt_box_center = wp.vec3(0.0, 0.5 * (self.belt_y_min + self.belt_y_max), 0.5 * self.table_height)
        belt_box_hy = 0.5 * (self.belt_y_max - self.belt_y_min)
        builder.add_shape_box(
            body=-1,
            hx=0.11,
            hy=belt_box_hy,
            hz=0.5 * self.table_height,
            xform=wp.transform(belt_box_center, wp.quat_identity()),
            cfg=shape_cfg,
            color=[0.18, 0.20, 0.23],
        )

        # 2. Konveyör Sonu: Sağlam Ürünlerin Transit Ulaştığı Yeşil Çıkış Bölgesi
        builder.add_shape_box(
            body=-1,
            hx=0.12,
            hy=0.14,
            hz=0.5 * self.table_height + 0.0005,
            xform=wp.transform(self.table_pos + wp.vec3(0.0, -0.42, 0.0), wp.quat_identity()),
            cfg=shape_cfg,
            color=[0.18, 0.55, 0.26],
        )

        # 3. Sol Bölge: Robot Kolun SADECE Hatalı / Defolu Ürünleri Ayırdığı Kırmızı Iskarta Tablası
        builder.add_shape_box(
            body=-1,
            hx=0.15,
            hy=0.35,
            hz=0.5 * self.table_height,
            xform=wp.transform(self.table_pos + wp.vec3(-0.26, -0.05, 0.0), wp.quat_identity()),
            cfg=shape_cfg,
            color=[0.62, 0.20, 0.20],
        )

        # 4. Uzaklaştırılmış Görsel 3B Tarama Kapısı (Y = +0.02, Robot Koldan 52 cm Uzakta)
        gate_cfg = newton.ModelBuilder.ShapeConfig(
            has_shape_collision=False,
            has_particle_collision=False,
        )
        gate_z_base = self.belt_top_z
        builder.add_shape_box(
            body=-1,
            hx=0.012,
            hy=0.015,
            hz=0.09,
            xform=wp.transform(wp.vec3(-0.125, self.scanner_y, gate_z_base + 0.09), wp.quat_identity()),
            cfg=gate_cfg,
            color=[0.15, 0.45, 0.75],
        )
        builder.add_shape_box(
            body=-1,
            hx=0.012,
            hy=0.015,
            hz=0.09,
            xform=wp.transform(wp.vec3(0.125, self.scanner_y, gate_z_base + 0.09), wp.quat_identity()),
            cfg=gate_cfg,
            color=[0.15, 0.45, 0.75],
        )
        builder.add_shape_box(
            body=-1,
            hx=0.14,
            hy=0.025,
            hz=0.018,
            xform=wp.transform(wp.vec3(0.0, self.scanner_y, gate_z_base + 0.19), wp.quat_identity()),
            cfg=gate_cfg,
            color=[0.10, 0.35, 0.65],
        )
        builder.add_shape_box(
            body=-1,
            hx=0.11,
            hy=0.003,
            hz=0.085,
            xform=wp.transform(wp.vec3(0.0, self.scanner_y, gate_z_base + 0.09), wp.quat_identity()),
            cfg=gate_cfg,
            color=[0.0, 0.88, 1.0],
        )

        if self.use_mujoco_contacts:
            condim_attr = builder.custom_attributes["mujoco:condim"]
            if condim_attr.values is None:
                condim_attr.values = {}
            for shape_idx in range(builder.shape_count):
                if builder.shape_body[shape_idx] in (12, 13):
                    condim_attr.values[shape_idx] = 4

        return builder

    def build_scene(self, franka_with_table: newton.ModelBuilder):
        rng = np.random.default_rng(42)
        density_range = [350.0, 450.0]

        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        for world_id in range(self.world_count):
            scene.begin_world()
            scene.add_builder(franka_with_table)
            self.add_products_and_conveyor_slats(scene, world_id, density_range, rng)
            scene.end_world()

        scene.add_ground_plane()
        return scene

    def _load_custom_mesh(self, mesh_path: str):
        import trimesh

        tm = trimesh.load(mesh_path, force="mesh")
        mesh_obj = newton.Mesh(
            vertices=np.asarray(tm.vertices, dtype=np.float32),
            indices=np.asarray(tm.faces, dtype=np.int32).flatten(),
        )
        if hasattr(mesh_obj, "build_sdf"):
            mesh_obj.build_sdf()
        return mesh_obj

    def add_products_and_conveyor_slats(
        self,
        scene: newton.ModelBuilder,
        world_id: int,
        density_range: list[float],
        rng: np.random.Generator,
    ):
        density = rng.uniform(density_range[0], density_range[1])
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=density, margin=0.0)

        ok_mesh = self._load_custom_mesh(self.ok_mesh_path) if self.ok_mesh_path else None
        defect_mesh = self._load_custom_mesh(self.defect_mesh_path) if self.defect_mesh_path else None

        # A. Ürünleri Tarama Kapısının (scanner_y = +0.02) gerisinde nötr gri/beyaz olarak başlat
        for i in range(self.cube_count):
            is_defective = int(self.defect_labels_np[i]) == 1
            defect_mode = self.incoming_product_batch[i]
            key = f"world_{world_id}/product_{i}_{defect_mode.upper()}"

            start_y = 0.12 + i * 0.12
            pos = wp.vec3(self.belt_center_x, start_y, self.belt_top_z + 0.5 * self.cube_size)
            rot = wp.quat_identity()
            body_xform = wp.transform(pos, rot)

            mesh_body = scene.add_body(xform=body_xform)
            half_size = 0.5 * self.cube_size
            cube_shape_idx = scene.shape_count

            # Tarama kapısından geçmeden önce tüm ürünler nötr gri/beyaz gelir
            product_color = [0.85, 0.85, 0.85]
            if world_id == 0:
                self.product_shape_indices.append(cube_shape_idx)

            if is_defective and defect_mesh is not None:
                scene.add_shape_mesh(
                    body=mesh_body,
                    mesh=defect_mesh,
                    scale=wp.vec3(1.0, 1.0, 1.0),
                    cfg=shape_cfg,
                    color=product_color,
                )
            elif (not is_defective) and ok_mesh is not None:
                scene.add_shape_mesh(
                    body=mesh_body,
                    mesh=ok_mesh,
                    scale=wp.vec3(1.0, 1.0, 1.0),
                    cfg=shape_cfg,
                    color=product_color,
                )
            else:
                if defect_mode == "swelling":
                    hx, hy, hz = half_size * 1.12, half_size * 1.10, half_size
                elif defect_mode == "dent":
                    hx, hy, hz = half_size * 0.86, half_size * 0.92, half_size
                else:
                    hx, hy, hz = half_size, half_size, half_size

                scene.add_shape_box(
                    body=mesh_body,
                    hx=hx,
                    hy=hy,
                    hz=hz,
                    cfg=shape_cfg,
                    label=key,
                    color=product_color,
                )

            if self.use_mujoco_contacts:
                condim_attr = scene.custom_attributes["mujoco:condim"]
                if condim_attr.values is None:
                    condim_attr.values = {}
                condim_attr.values[cube_shape_idx] = 4

        # B. Konveyörün hareketini görsel olarak belli eden çarpışmasız şeritler/rulolar (slats)
        slat_cfg = newton.ModelBuilder.ShapeConfig(
            density=100.0,
            margin=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        gravcomp_body = scene.custom_attributes["mujoco:gravcomp"]
        if gravcomp_body.values is None:
            gravcomp_body.values = {}

        belt_span = self.belt_y_max - self.belt_y_min
        for s in range(self.slat_count):
            slat_y = self.belt_y_min + (s / float(self.slat_count)) * belt_span
            slat_pos = wp.vec3(self.belt_center_x, slat_y, self.belt_top_z + 0.001)
            slat_body = scene.add_body(xform=wp.transform(slat_pos, wp.quat_identity()))
            gravcomp_body.values[slat_body] = 1.0
            scene.add_shape_box(
                body=slat_body,
                hx=0.105,
                hy=0.007,
                hz=0.0015,
                cfg=slat_cfg,
                label=f"world_{world_id}/conveyor_slat_{s}",
                color=[0.42, 0.45, 0.50],
            )

    def setup_ik(self):
        self.ee_index = 11
        body_q_np = self.state.body_q.numpy()
        self.ee_tf = wp.transform(*body_q_np[self.ee_index])
        init_ee_pos = body_q_np[self.ee_index][:3]
        self.home_pos = wp.vec3(init_ee_pos)

        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_index,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([self.home_pos] * self.world_count, dtype=wp.vec3),
        )

        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_index,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.transform_get_rotation(self.ee_tf)[:4]] * self.world_count, dtype=wp.vec4),
        )

        ik_dofs = self.model_single.joint_coord_count
        self.joint_limit_lower = wp.clone(self.model.joint_limit_lower.reshape((self.world_count, -1))[:, :ik_dofs])
        self.joint_limit_upper = wp.clone(self.model.joint_limit_upper.reshape((self.world_count, -1))[:, :ik_dofs])

        self.obj_joint_limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.joint_limit_lower.flatten(),
            joint_limit_upper=self.joint_limit_upper.flatten(),
        )

        self.joint_q_ik = wp.clone(self.model.joint_q.reshape((self.world_count, -1))[:, :ik_dofs])
        self.ik_iters = 24

        self.ik_solver = ik.IKSolver(
            model=self.model_single,
            n_problems=self.world_count,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

    def setup_tasks(self):
        # example_ik_cube_stacking (3).py içindeki statik görev ve hız yapısı BİREBİR korundu
        defective_indices = [i for i, flag in enumerate(self.defect_labels_np) if int(flag) == 1]
        if not defective_indices:
            defective_indices = [0]

        phase_durations = [
            max(0.20, self.task_time),               # APPROACH
            max(0.18, self.task_time * 0.85),        # REFINE_APPROACH
            max(0.35, self.grasp_time),              # GRASP (Sabit güvenli sıkma süresi)
            max(0.18, self.task_time * 0.85),        # LIFT
            max(0.15, self.task_time * 0.55),        # MOVE_TO_DROP_OFF (Hızlı taşıma)
            max(0.18, self.task_time * 0.80),        # REFINE_DROP_OFF
            max(0.30, self.grasp_time * 0.85),       # RELEASE (Sabit kontrollü bırakma)
            max(0.15, self.task_time * 0.60),        # RETRACT
            max(0.15, self.task_time * 0.50),        # HOME (Hızlı dönüş)
        ]

        task_per_object = 9
        task_schedule = []
        task_durations = []
        task_object = []
        task_defect_slot = []

        for slot_idx, prod_idx in enumerate(defective_indices):
            task_schedule.extend(
                [
                    TaskType.APPROACH,
                    TaskType.REFINE_APPROACH,
                    TaskType.GRASP,
                    TaskType.LIFT,
                    TaskType.MOVE_TO_DROP_OFF,
                    TaskType.REFINE_DROP_OFF,
                    TaskType.RELEASE,
                    TaskType.RETRACT,
                    TaskType.HOME,
                ]
            )
            task_durations.extend(phase_durations)
            task_object.extend([self.robot_body_count + prod_idx] * task_per_object)
            task_defect_slot.extend([slot_idx] * task_per_object)

        self.task_counter = len(task_schedule)
        self.task_schedule = wp.array(task_schedule, shape=(self.task_counter), dtype=wp.int32)
        self.task_time_soft_limits = wp.array(task_durations, dtype=float)
        self.task_object = wp.array(task_object, shape=(self.task_counter), dtype=wp.int32)
        self.task_defect_slot = wp.array(task_defect_slot, shape=(self.task_counter), dtype=wp.int32)

        self.task_init_body_q = wp.clone(self.state_0.body_q)
        self.task_idx = wp.zeros(self.world_count, dtype=wp.int32)
        self.task_dt = self.frame_dt
        self.task_time_elapsed = wp.zeros(self.world_count, dtype=wp.float32)

        self.ee_pos_target = wp.zeros(self.world_count, dtype=wp.vec3)
        self.ee_pos_target_interpolated = wp.zeros(self.world_count, dtype=wp.vec3)
        self.ee_rot_target = wp.zeros(self.world_count, dtype=wp.vec4)
        self.ee_rot_target_interpolated = wp.zeros(self.world_count, dtype=wp.vec4)
        self.gripper_target_interpolated = wp.zeros(shape=(self.world_count, 2), dtype=wp.float32)

    def set_joint_targets(self):
        wp.launch(
            set_target_pose_kernel,
            dim=self.world_count,
            inputs=[
                self.task_schedule,
                self.task_time_soft_limits,
                self.task_object,
                self.task_defect_slot,
                self.task_idx,
                self.task_time_elapsed,
                self.task_dt,
                self.task_offset_approach,
                self.task_offset_lift,
                self.task_offset_retract,
                self.drop_off_defect_pos,
                self.pickup_gate_pos,
                self.cube_size,
                self.home_pos,
                self.task_init_body_q,
                self.state_0.body_q,
                self.ee_index,
                self.num_bodies_per_world,
            ],
            outputs=[
                self.ee_pos_target,
                self.ee_pos_target_interpolated,
                self.ee_rot_target,
                self.ee_rot_target_interpolated,
                self.gripper_target_interpolated,
            ],
        )

        self.pos_obj.set_target_positions(self.ee_pos_target_interpolated)
        self.rot_obj.set_target_rotations(self.ee_rot_target_interpolated)

        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)

        joint_target_q_view = self.control.joint_target_q.reshape((self.world_count, -1))
        wp.copy(dest=joint_target_q_view[:, :7], src=self.joint_q_ik[:, :7])
        wp.copy(dest=joint_target_q_view[:, 7:9], src=self.gripper_target_interpolated[:, :2])

        wp.launch(
            advance_task_kernel,
            dim=self.world_count,
            inputs=[
                self.task_schedule,
                self.task_object,
                self.task_time_soft_limits,
                self.ee_pos_target,
                self.ee_rot_target,
                self.state_0.body_q,
                self.pickup_stop_y,
                self.num_bodies_per_world,
                self.ee_index,
            ],
            outputs=[
                self.task_idx,
                self.task_time_elapsed,
                self.task_init_body_q,
            ],
        )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        newton.examples.add_mujoco_contacts_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
        parser.add_argument("--conveyor-speed", type=float, default=0.18, help="Conveyor belt speed (m/s).")
        parser.add_argument("--task-time", type=float, default=0.35, help="Base task duration in seconds (0.30-0.40 recommended).")
        parser.add_argument("--grasp-time", type=float, default=0.35, help="Fixed safe duration for GRASP/RELEASE (seconds).")
        parser.add_argument("--ok-mesh", type=str, default="", help="Path to intact 3D mesh (.obj/.stl).")
        parser.add_argument("--defect-mesh", type=str, default="", help="Path to defective 3D mesh (.obj/.stl).")
        return parser


if __name__ == "__main__":
    if "ipykernel" in sys.modules or "google.colab" in sys.modules or "-f" in sys.argv:
        sys.argv = [
            sys.argv[0],
            "--viewer",
            "usd",
            "--output-path",
            "ayristirma.usd",
            "--world-count",
            "1",
            "--num-frames",
            "2400",
        ]

    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)