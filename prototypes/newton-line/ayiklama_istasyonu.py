# Ayıklama istasyonu (İstasyon 2): doğrusal bant + Franka kol + vakumlu tutucu.
# Temel: prototypes/sorting-line-v0/example_ik_cube_stacking.py (ekibin örneği).
# Robot, PD kazançları, IK ve görev sırası korunmuştur. Değişenler:
#   - Küpler yerine hizalı OBJ ürünler (görünen: mesh, fizik: gizli küçük kutu)
#   - Kararlar dışarıdan (kabul -> bantta devam, kalite_sorumlusu/ret -> robot alır)
#   - Parmaklar hep açık, kavrama vakum ile (ürün kol ucuna bağlanır)
#   - aci: vantuzun yaklaşma açısı (0 üstten, 45 çapraz, 90 tam yandan), robot tarafından
#   - Bırakılan ürünler yan yana dizilir

import enum
import time
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation as R

import newton
import newton.examples
import newton.ik as ik


VANTUZ_BOY = wp.constant(0.040)   # parmak uçlarından vakum kabının ucuna kadar [m]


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
    task_drop_pos: wp.array[wp.vec3],
    pickup_gate_pos: wp.vec3,
    slot_spacing: float,
    home_pos: wp.vec3,
    task_init_body_q: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    ee_index: int,
    num_bodies_per_world: int,
    robot_body_count: int,
    prod_top: wp.array[float],
    prod_side_r: wp.array[float],
    prod_side_dz: wp.array[float],
    yan_aci: float,
    robot_taban: wp.vec3,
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
    p = cube_body_index - robot_body_count

    task_time_elapsed[tid] += task_dt
    t = wp.min(1.0, task_time_elapsed[tid] / task_time_soft_limit)

    ee_body_id = tid * num_bodies_per_world + ee_index
    ee_pos_prev = wp.transform_get_translation(task_init_body_q[ee_body_id])
    ee_quat_prev = wp.transform_get_rotation(task_init_body_q[ee_body_id])

    obj_body_id = tid * num_bodies_per_world + cube_body_index
    obj_pos_current = wp.transform_get_translation(body_q[obj_body_id])

    # Vantuz yönü: yan_aci = 0 -> üstten (aşağı bakar); >0 -> banda doğru eğik (45 = çapraz, 90 = tam yandan)
    q_down = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    q_tool = q_down
    grip_off = wp.vec3(0.0, 0.0, prod_top[p] + 0.004 + VANTUZ_BOY)
    app_off = grip_off + task_offset_approach
    if yan_aci > 0.001:
        q_tool = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -yan_aci) * q_down
        yon = wp.vec3(wp.sin(yan_aci), 0.0, -wp.cos(yan_aci))           # vantuzun baktığı yön
        temas = wp.vec3(-prod_side_r[p], 0.0, prod_side_dz[p])           # ürünün robot tarafındaki yüzeyi
        grip_off = temas - (0.004 + VANTUZ_BOY) * yon                    # vakum kabının ucu yüzeye değer
        app_off = temas - (0.05 + VANTUZ_BOY) * yon

    # Her görevin kendi bırakma noktası var (ret bir yanda, kalite sorumlusu diğer yanda)
    active_drop_pos = task_drop_pos[idx]

    # Bırakırken robot gövdesiyle bırakma noktasına döner: vantuz yönü ve temas ofseti dikey eksen
    # etrafında döndürülür (ürün dik kalır, sadece kendi ekseninde döner). Alırken bant robotun tam
    # önünde (dönüş 0), bu yüzden alma hareketi değişmez.
    yaw = wp.atan2(active_drop_pos[1] - robot_taban[1], active_drop_pos[0] - robot_taban[0])
    q_yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    q_drop = q_yaw * q_tool
    drop_off = wp.quat_rotate(q_yaw, grip_off)

    ee_quat_target = q_tool
    t_gripper = 0.0

    if task == TaskType.APPROACH.value:
        ee_pos_target[tid] = pickup_gate_pos + app_off
    elif task == TaskType.REFINE_APPROACH.value:
        ee_pos_target[tid] = obj_pos_current + grip_off
    elif task == TaskType.GRASP.value:
        ee_pos_target[tid] = ee_pos_prev
        ee_quat_target = ee_quat_prev
        t_gripper = t
    elif task == TaskType.LIFT.value:
        ee_pos_target[tid] = ee_pos_prev + task_offset_lift
        ee_quat_target = ee_quat_prev
        t_gripper = 1.0
    elif task == TaskType.MOVE_TO_DROP_OFF.value:
        ee_pos_target[tid] = active_drop_pos + drop_off + task_offset_lift
        ee_quat_target = q_drop
        t_gripper = 1.0
    elif task == TaskType.REFINE_DROP_OFF.value:
        ee_pos_target[tid] = active_drop_pos + drop_off
        ee_quat_target = q_drop
        t_gripper = 1.0
    elif task == TaskType.RELEASE.value:
        ee_pos_target[tid] = active_drop_pos + drop_off
        ee_quat_target = q_drop
        t_gripper = 1.0 - t
    elif task == TaskType.RETRACT.value:
        ee_pos_target[tid] = active_drop_pos + drop_off + task_offset_retract
        ee_quat_target = q_drop
    elif task == TaskType.HOME.value:
        ee_pos_target[tid] = home_pos
        ee_quat_target = q_down
    else:
        ee_pos_target[tid] = home_pos
        ee_quat_target = q_down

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

    obj_body_id = tid * num_bodies_per_world + task_object[idx]
    obj_pos_current = wp.transform_get_translation(body_q[obj_body_id])
    object_ready_at_gate = True
    if task == TaskType.APPROACH.value:
        object_ready_at_gate = wp.abs(obj_pos_current[1] - pickup_stop_y) < 0.008

    if (
        task_time_elapsed[tid] >= task_time_soft_limit
        and pos_err < 0.006
        and rot_err < 4.0
        and object_ready_at_gate
        and task_idx[tid] < wp.len(task_time_soft_limits) - 1
    ):
        task_idx[tid] += 1
        task_time_elapsed[tid] = 0.0

        body_id_start = tid * num_bodies_per_world
        for i in range(num_bodies_per_world):
            body_id = body_id_start + i
            task_init_body_q[body_id] = body_q[body_id]


def _tf_mat(t):
    M = np.eye(4)
    M[:3, :3] = R.from_quat(t[3:7]).as_matrix()
    M[:3, 3] = t[:3]
    return M


def _mat_tf(M):
    return np.concatenate([M[:3, 3], R.from_matrix(M[:3, :3]).as_quat()])


KARAR_RENK = {
    "kabul": (0.18, 0.85, 0.28),             # yeşil
    "kalite_sorumlusu": (0.96, 0.62, 0.10),  # turuncu
    "ret": (0.92, 0.15, 0.15),               # kırmızı
}


class AyiklamaIstasyonu:
    URUN_BOYU = 0.085   # ürünün en uzun kenarı [m] (robot istasyonu ölçeği)

    def __init__(self, viewer, args, urunler, aci=0.0):
        """urunler: [{"ad", "kategori", "karar", "mesh_path"}, ...]  (bant sırası)"""
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.collide_substeps = False

        self.world_count = 1
        self.headless = getattr(args, "headless", False)
        self.verbose = getattr(args, "verbose", False)
        self.conveyor_speed = getattr(args, "conveyor_speed", 0.18)
        self.task_time = getattr(args, "task_time", 0.35)
        self.grasp_time = getattr(args, "grasp_time", 0.35)
        self.aci = float(aci)                       # 0 üstten, 45 çapraz, 90 tam yandan
        self.yan_aci = float(np.radians(self.aci))

        self.viewer = viewer
        self.viewer.picking_enabled = False

        self.urunler = urunler
        self.cube_size = 0.03                      # gizli fizik kutusunun kenarı
        self.cube_count = len(urunler)
        self.slat_count = 15
        self.slot_spacing = 0.10
        self.incoming_product_batch = [u["ad"] for u in urunler]
        self.scanned_flags = [False] * self.cube_count
        self.product_shape_indices: list[int] = []

        self.defect_labels_np = np.array([0 if u["karar"] == "kabul" else 1 for u in urunler], dtype=np.int32)
        self.product_defective_flags = wp.array(self.defect_labels_np, dtype=wp.int32)

        # Ürün mesh'leri ve vantuz temas noktaları (gövde çerçevesinde)
        self.urun_mesh, top, side_r, side_dz = [], [], [], []
        for u in urunler:
            mesh, z_off, t_, r_, dz_ = self._hazirla_urun(u["mesh_path"])
            self.urun_mesh.append((mesh, z_off))
            top.append(t_); side_r.append(r_); side_dz.append(dz_)
        self.prod_top = wp.array(np.array(top, dtype=np.float32), dtype=float)
        self.prod_side_r = wp.array(np.array(side_r, dtype=np.float32), dtype=float)
        self.prod_side_dz = wp.array(np.array(side_dz, dtype=np.float32), dtype=float)

        self.table_height = 0.1
        self.table_pos = wp.vec3(0.0, -0.5, 0.5 * self.table_height)
        self.table_top_center = self.table_pos + wp.vec3(0.0, 0.0, 0.5 * self.table_height)
        self.robot_base_pos = self.table_top_center + wp.vec3(-0.62, 0.0, 0.0)   # vantuz için 12 cm geri

        self.belt_center_x = float(self.table_top_center[0])
        self.belt_top_z = float(self.table_top_center[2])
        self.belt_y_min = -1.02
        self.belt_y_max = 0.66
        self.scanner_y = 0.02
        self.pickup_stop_y = float(self.table_top_center[1])
        self.ok_exit_y = self.belt_y_min + 0.06

        self.pickup_gate_pos = wp.vec3(self.belt_center_x, self.pickup_stop_y, self.belt_top_z + 0.5 * self.cube_size)

        self.task_offset_approach = wp.vec3(0.0, 0.0, 0.06)
        self.task_offset_lift = wp.vec3(0.0, 0.0, 0.15)
        self.task_offset_retract = wp.vec3(0.0, 0.0, 0.10)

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
        wp.copy(self.control.joint_target_q, self.model.joint_q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.setup_ik()
        self.setup_tasks()

        # Vakum durumu
        self.vakum_urun, self.vakum_ofset, self.vakum_log = None, None, []
        self.durus_suresi = 0.0          # bandın robot için durduğu toplam süre [s]
        self.durus_log, self._onceki_durum = [], False   # [ürün, başlangıç, bitiş]

        if self.headless:
            self.viewer = newton.viewer.ViewerNull()
        self.viewer.set_model(self.model)

        self.capture()
        self.episode_steps = 0
        print(f"Ayıklama istasyonu: {self.cube_count} ürün, robot alacak: {int(self.defect_labels_np.sum())}, "
              f"vantuz açısı {self.aci:.0f}° ({'üstten' if self.aci == 0 else 'çapraz' if self.aci < 80 else 'yandan'})")

    # ---- Ürün mesh'i: ortala, ölçekle, vantuz temas noktalarını hesapla ----
    def _hazirla_urun(self, path):
        m = trimesh.load(path, force="mesh")
        m.apply_translation(-m.bounds.mean(axis=0))
        m.apply_scale(self.URUN_BOYU / m.extents.max())
        v = m.vertices
        zmin, h = v[:, 2].min(), m.extents[2]
        z_off = -0.5 * self.cube_size - zmin              # mesh tabanı = gizli kutunun tabanı
        top = -0.5 * self.cube_size + h                   # gövde çerçevesinde ürünün tepesi
        # temas yüksekliği: tam yandan -> gövde ortası (0.4h), çaprazda -> üst gövde/omuz (0.75h)
        oran = 0.4 if self.aci >= 80 else 0.75
        dz = -0.5 * self.cube_size + oran * h
        bant = v[(v[:, 2] > zmin + (oran - 0.1) * h) & (v[:, 2] < zmin + (oran + 0.1) * h)]
        r = float(-bant[:, 0].min()) if len(bant) else 0.5 * m.extents[0]   # robot tarafındaki (-x) yüzey
        mesh = newton.Mesh(vertices=v.astype(np.float32), indices=m.faces.astype(np.int32).flatten(),
                           compute_inertia=False)
        return mesh, float(z_off), float(top), r, float(dz)

    def capture(self):
        self.graph = None
        self.graph_ik = None
        if not wp.get_device().is_cuda:          # Mac / CPU: CUDA grafiği yok, adımlar doğrudan çalışır
            return
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph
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

    # ---- Karar okuma kapısı: ürün geçerken kararına göre renklenir ----
    def _karar_kapisi(self):
        if all(self.scanned_flags):
            return
        pos = self.state_0.body_q.numpy()[self.robot_body_count: self.robot_body_count + self.cube_count, :3]
        for i in range(self.cube_count):
            if self.scanned_flags[i] or float(pos[i, 1]) > self.scanner_y:
                continue
            self.scanned_flags[i] = True
            u = self.urunler[i]
            renk = KARAR_RENK.get(u["karar"], (0.85, 0.85, 0.85))
            if hasattr(self.model, "shape_color") and i < len(self.product_shape_indices):
                s = self.product_shape_indices[i]
                self.model.shape_color[s: s + 1].fill_(wp.vec3(*renk))
            hedef = "bantta devam" if u["karar"] == "kabul" else "robot alacak"
            if not getattr(self, "sessiz", False):
              print(f"[KAPI t={self.sim_time:5.2f}s] ürün {i} {u['ad']:<20} karar: {u['karar']:<16} -> {hedef}")

    # ---- Vakum: GRASP'ta açılır, ürün kol ucuna bağlanır; RELEASE sonrası kapanır ----
    def _vakum(self):
        idx = int(self.task_idx.numpy()[0])
        gorev = int(self.task_schedule.numpy()[idx])
        govde = int(self.task_object.numpy()[idx])
        bq = self.state_0.body_q.numpy()
        if self.vakum_urun is None and gorev in (TaskType.GRASP, TaskType.LIFT):
            self.vakum_urun = govde
            self.vakum_ofset = np.linalg.inv(_tf_mat(bq[self.ee_index])) @ _tf_mat(bq[govde])
            self.vakum_log.append((round(self.sim_time, 2), "AÇIK", govde - self.robot_body_count))
        elif self.vakum_urun is not None and gorev in (TaskType.RETRACT, TaskType.HOME, TaskType.APPROACH):
            self.vakum_log.append((round(self.sim_time, 2), "KAPALI", self.vakum_urun - self.robot_body_count))
            self.vakum_urun = None
        if self.vakum_urun is not None:
            yeni = _mat_tf(_tf_mat(bq[self.ee_index]) @ self.vakum_ofset)
            bq[self.vakum_urun] = yeni
            self.state_0.body_q.assign(bq)
            i = self.vakum_urun - self.robot_body_count
            jq = self.state_0.joint_q.numpy()
            jq[self.robot_q_count + 7 * i: self.robot_q_count + 7 * i + 7] = yeni
            self.state_0.joint_q.assign(jq)
            jqd = self.state_0.joint_qd.numpy()
            jqd[self.robot_qd_count + 6 * i: self.robot_qd_count + 6 * i + 6] = 0.0
            self.state_0.joint_qd.assign(jqd)

    def _bant_duruyor_mu(self):
        """Robotun alacağı bir ürün durma çizgisindeyse onun numarasını döndürür (bant durur), yoksa None.
        Tolerans 6 mm: robotun 'ürün geldi' toleransından (8 mm) sıkı, böylece bant robottan önce durmaz."""
        pos = self.state_0.body_q.numpy()[self.robot_body_count: self.robot_body_count + self.cube_count, :3]
        ust_sinir = self.belt_top_z + 0.5 * self.cube_size + 0.025
        for i in range(self.cube_count):
            if (self.defect_labels_np[i] == 1 and abs(pos[i, 1] - self.pickup_stop_y) < 0.006
                    and abs(pos[i, 0] - self.belt_center_x) < 0.07 and pos[i, 2] < ust_sinir):
                return i
        return None

    def step(self):
        bekleyen = self._bant_duruyor_mu()
        duruyor = bekleyen is not None
        if duruyor and self.sim_time > 0.0:
            self.durus_suresi += self.frame_dt
        if duruyor != self._onceki_durum:                      # duruş başladı / bitti
            if duruyor:
                self.durus_log.append([bekleyen, round(self.sim_time, 2), None])
            elif self.durus_log:
                self.durus_log[-1][2] = round(self.sim_time, 2)
            self._onceki_durum = duruyor
        hiz = 0.0 if duruyor else self.conveyor_speed
        if self.conveyor_speed > 0.0:
            wp.launch(
                update_conveyor_kernel,
                dim=self.world_count,
                inputs=[
                    self.state_0.body_q, self.state_0.body_qd, self.state_0.joint_q, self.state_0.joint_qd,
                    self.product_defective_flags, self.task_schedule, self.task_object, self.task_idx,
                    self.robot_body_count, self.num_bodies_per_world, self.robot_q_count, self.robot_qd_count,
                    self.num_q_per_world, self.num_qd_per_world, self.cube_count, self.slat_count,
                    hiz, self.pickup_stop_y, self.belt_center_x, self.belt_top_z,
                    self.belt_y_min, self.belt_y_max, self.ok_exit_y, self.cube_size, self.frame_dt,
                ],
            )
        self._karar_kapisi()
        self._vakum()
        self.set_joint_targets()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        if self.episode_steps > 1:
            self.sim_time += self.frame_dt
        self.episode_steps += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def build_franka_with_table(self):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform(self.robot_base_pos, wp.quat_identity()),
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
        )
        builder.joint_q[:9] = [-3.6802115e-03, 2.3901723e-02, 3.6804110e-03, -2.3683236e00,
                               -1.2918962e-04, 2.3922248e00, 7.8549200e-01, 0.0, 0.0]
        builder.joint_target_q[:9] = [-3.6802115e-03, 2.3901723e-02, 3.6804110e-03, -2.3683236e00,
                                      -1.2918962e-04, 2.3922248e00, 7.8549200e-01, 1.0, 1.0]
        builder.joint_target_ke[:9] = [6500, 6500, 5000, 5000, 3000, 3000, 3000, 150, 150]
        builder.joint_target_kd[:9] = [450, 450, 350, 350, 200, 200, 200, 10, 10]
        builder.joint_effort_limit[:9] = [87, 87, 87, 87, 12, 12, 12, 100, 100]
        builder.joint_armature[:9] = [0.3] * 4 + [0.11] * 3 + [0.15] * 2

        # Görünür vakumlu tutucu: parmak uçlarından ileri uzanan gövde + uçta vakum kabı (sadece görsel)
        vantuz_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False,
                                                     density=0.0)
        L = float(VANTUZ_BOY)
        builder.add_shape_cylinder(body=11, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * (L - 0.008)), wp.quat_identity()),
                                   radius=0.009, half_height=0.5 * (L - 0.008), cfg=vantuz_cfg,
                                   color=[0.55, 0.57, 0.60], label="vantuz_govde")
        builder.add_shape_cylinder(body=11, xform=wp.transform(wp.vec3(0.0, 0.0, L - 0.004), wp.quat_identity()),
                                   radius=0.022, half_height=0.004, cfg=vantuz_cfg,
                                   color=[0.12, 0.35, 0.75], label="vantuz_kap")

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

        belt_box_center = wp.vec3(0.0, 0.5 * (self.belt_y_min + self.belt_y_max), 0.5 * self.table_height)
        builder.add_shape_box(body=-1, hx=0.11, hy=0.5 * (self.belt_y_max - self.belt_y_min), hz=0.5 * self.table_height,
                              xform=wp.transform(belt_box_center, wp.quat_identity()), cfg=shape_cfg,
                              color=[0.18, 0.20, 0.23])
        builder.add_shape_box(body=-1, hx=0.12, hy=0.14, hz=0.5 * self.table_height + 0.0005,
                              xform=wp.transform(self.table_pos + wp.vec3(0.0, -0.42, 0.0), wp.quat_identity()),
                              cfg=shape_cfg, color=[0.18, 0.55, 0.26])
        # Ayıklama masası iki bölge: ret (kırmızı, y < -0.5) ve kalite sorumlusu (turuncu, y > -0.5)
        builder.add_shape_box(body=-1, hx=0.15, hy=0.225, hz=0.5 * self.table_height,
                              xform=wp.transform(self.table_pos + wp.vec3(-0.26, -0.225, 0.0), wp.quat_identity()),
                              cfg=shape_cfg, color=[0.70, 0.18, 0.18])
        builder.add_shape_box(body=-1, hx=0.15, hy=0.225, hz=0.5 * self.table_height,
                              xform=wp.transform(self.table_pos + wp.vec3(-0.26, 0.225, 0.0), wp.quat_identity()),
                              cfg=shape_cfg, color=[0.92, 0.55, 0.12])

        gate_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
        z0 = self.belt_top_z
        for x in (-0.125, 0.125):
            builder.add_shape_box(body=-1, hx=0.012, hy=0.015, hz=0.09,
                                  xform=wp.transform(wp.vec3(x, self.scanner_y, z0 + 0.09), wp.quat_identity()),
                                  cfg=gate_cfg, color=[0.15, 0.45, 0.75])
        builder.add_shape_box(body=-1, hx=0.14, hy=0.025, hz=0.018,
                              xform=wp.transform(wp.vec3(0.0, self.scanner_y, z0 + 0.19), wp.quat_identity()),
                              cfg=gate_cfg, color=[0.10, 0.35, 0.65])
        return builder

    def build_scene(self, franka_with_table):
        rng = np.random.default_rng(42)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        scene.begin_world()
        scene.add_builder(franka_with_table)
        self.add_products_and_conveyor_slats(scene, 0, [350.0, 450.0], rng)
        scene.end_world()
        scene.add_ground_plane()
        return scene

    def add_products_and_conveyor_slats(self, scene, world_id, density_range, rng):
        density = rng.uniform(density_range[0], density_range[1])
        box_cfg = newton.ModelBuilder.ShapeConfig(density=density, margin=0.0)
        if hasattr(box_cfg, "is_visible"):
            box_cfg.is_visible = False
        vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False, density=0.0)

        half = 0.5 * self.cube_size
        for i, u in enumerate(self.urunler):
            pos = wp.vec3(self.belt_center_x, 0.12 + i * 0.12, self.belt_top_z + half)
            body = scene.add_body(xform=wp.transform(pos, wp.quat_identity()))
            scene.add_shape_box(body=body, hx=half, hy=half, hz=half, cfg=box_cfg, label=f"urun_{i}_{u['ad']}_fizik")
            mesh, z_off = self.urun_mesh[i]
            self.product_shape_indices.append(scene.shape_count)
            scene.add_shape_mesh(body=body, mesh=mesh, xform=wp.transform(wp.vec3(0.0, 0.0, z_off), wp.quat_identity()),
                                 cfg=vis_cfg, color=[0.85, 0.85, 0.85], label=f"urun_{i}_{u['ad']}")

        slat_cfg = newton.ModelBuilder.ShapeConfig(density=100.0, margin=0.0, has_shape_collision=False,
                                                   has_particle_collision=False)
        gravcomp_body = scene.custom_attributes["mujoco:gravcomp"]
        if gravcomp_body.values is None:
            gravcomp_body.values = {}
        span = self.belt_y_max - self.belt_y_min
        for s in range(self.slat_count):
            y = self.belt_y_min + (s / float(self.slat_count)) * span
            sb = scene.add_body(xform=wp.transform(wp.vec3(self.belt_center_x, y, self.belt_top_z + 0.001), wp.quat_identity()))
            gravcomp_body.values[sb] = 1.0
            scene.add_shape_box(body=sb, hx=0.105, hy=0.007, hz=0.0015, cfg=slat_cfg, color=[0.42, 0.45, 0.50])

    def setup_ik(self):
        self.ee_index = 11
        body_q_np = self.state.body_q.numpy()
        self.ee_tf = wp.transform(*body_q_np[self.ee_index])
        self.home_pos = wp.vec3(body_q_np[self.ee_index][:3])
        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_index, link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([self.home_pos] * self.world_count, dtype=wp.vec3))
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_index, link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.transform_get_rotation(self.ee_tf)[:4]] * self.world_count, dtype=wp.vec4))
        ik_dofs = self.model_single.joint_coord_count
        self.joint_limit_lower = wp.clone(self.model.joint_limit_lower.reshape((self.world_count, -1))[:, :ik_dofs])
        self.joint_limit_upper = wp.clone(self.model.joint_limit_upper.reshape((self.world_count, -1))[:, :ik_dofs])
        self.obj_joint_limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.joint_limit_lower.flatten(), joint_limit_upper=self.joint_limit_upper.flatten())
        self.joint_q_ik = wp.clone(self.model.joint_q.reshape((self.world_count, -1))[:, :ik_dofs])
        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(
            model=self.model_single, n_problems=self.world_count,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1, jacobian_mode=ik.IKJacobianType.ANALYTIC)

    def setup_tasks(self):
        secilen = [i for i, f in enumerate(self.defect_labels_np) if int(f) == 1]
        sureler = [
            max(0.20, self.task_time), max(0.18, self.task_time * 0.85), max(0.35, self.grasp_time),
            max(0.18, self.task_time * 0.85), max(0.15, self.task_time * 0.55), max(0.18, self.task_time * 0.80),
            max(0.30, self.grasp_time * 0.85), max(0.15, self.task_time * 0.60), max(0.15, self.task_time * 0.50),
        ]
        # Bırakma noktaları robotun önünde değil, iki yanında (robot tabanı y = -0.50)
        y_ret = [-0.68, -0.78, -0.88]        # ret: robotun bir yanı
        y_kalite = [-0.32, -0.22, -0.12]     # kalite sorumlusu: diğer yanı
        x_sira = [-0.22, -0.32]              # 3'ten fazlası ikinci sıraya
        sayac = {"ret": 0, "kalite_sorumlusu": 0}
        schedule, durations, objects, slots, drops = [], [], [], [], []
        self.birakma_yeri = {}
        for slot, pi in enumerate(secilen):
            karar = self.urunler[pi]["karar"] if self.urunler[pi]["karar"] in sayac else "ret"
            k = sayac[karar]; sayac[karar] += 1
            ys = y_ret if karar == "ret" else y_kalite
            x = x_sira[min(k // len(ys), len(x_sira) - 1)]
            drop = wp.vec3(x, ys[k % len(ys)], float(self.table_top_center[2]) + 0.5 * self.cube_size)
            self.birakma_yeri[pi] = karar
            schedule.extend(list(TaskType))
            durations.extend(sureler)
            objects.extend([self.robot_body_count + pi] * 9)
            slots.extend([slot] * 9)
            drops.extend([drop] * 9)
        if not secilen:                    # robotun alacağı ürün yok: robot evde bekler
            schedule, durations, objects, slots = [int(TaskType.HOME)], [1.0], [self.robot_body_count], [0]
            drops = [wp.vec3(-0.22, -0.68, float(self.table_top_center[2]) + 0.5 * self.cube_size)]
        self.task_drop_pos = wp.array(drops, dtype=wp.vec3)
        self.task_counter = len(schedule)
        self.task_schedule = wp.array(schedule, dtype=wp.int32)
        self.task_time_soft_limits = wp.array(durations, dtype=float)
        self.task_object = wp.array(objects, dtype=wp.int32)
        self.task_defect_slot = wp.array(slots, dtype=wp.int32)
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
                self.task_schedule, self.task_time_soft_limits, self.task_object, self.task_defect_slot,
                self.task_idx, self.task_time_elapsed, self.task_dt,
                self.task_offset_approach, self.task_offset_lift, self.task_offset_retract,
                self.task_drop_pos, self.pickup_gate_pos, self.slot_spacing, self.home_pos,
                self.task_init_body_q, self.state_0.body_q, self.ee_index, self.num_bodies_per_world,
                self.robot_body_count, self.prod_top, self.prod_side_r, self.prod_side_dz, self.yan_aci,
                self.robot_base_pos,
            ],
            outputs=[
                self.ee_pos_target, self.ee_pos_target_interpolated, self.ee_rot_target,
                self.ee_rot_target_interpolated, self.gripper_target_interpolated,
            ],
        )
        self.pos_obj.set_target_positions(self.ee_pos_target_interpolated)
        self.rot_obj.set_target_rotations(self.ee_rot_target_interpolated)
        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)

        view = self.control.joint_target_q.reshape((self.world_count, -1))
        wp.copy(dest=view[:, :7], src=self.joint_q_ik[:, :7])
        hedef = self.control.joint_target_q.numpy()
        hedef[7:9] = 0.0                                       # parmaklar kapalı: tutan parmak değil vantuz
        self.control.joint_target_q.assign(hedef)

        wp.launch(
            advance_task_kernel,
            dim=self.world_count,
            inputs=[
                self.task_schedule, self.task_object, self.task_time_soft_limits, self.ee_pos_target,
                self.ee_rot_target, self.state_0.body_q, self.pickup_stop_y, self.num_bodies_per_world, self.ee_index,
            ],
            outputs=[self.task_idx, self.task_time_elapsed, self.task_init_body_q],
        )

    def _yer(self, p):
        if p[0] < -0.11:
            return "ret bölgesi" if p[1] < -0.5 else "kalite bölgesi"
        if abs(p[0]) < 0.11 and p[1] < -0.7:
            return "bant çıkışı"
        return "bantta / arada"

    BEKLENEN = {"kabul": "bant çıkışı", "ret": "ret bölgesi", "kalite_sorumlusu": "kalite bölgesi"}

    def bitti_mi(self):
        """Her ürün varması gereken yere vardıysa ve robot işini bitirdiyse True."""
        if self.vakum_urun is not None or int(self.task_idx.numpy()[0]) < self.task_counter - 1:
            return False
        bq = self.state_0.body_q.numpy()[self.robot_body_count: self.robot_body_count + self.cube_count, :3]
        return all(self._yer(p) == self.BEKLENEN[u["karar"]] for p, u in zip(bq, self.urunler))

    def sonuclar(self):
        """Her ürün için ayıklama kaydı (parti içi zamanlar)."""
        bq = self.state_0.body_q.numpy()[self.robot_body_count: self.robot_body_count + self.cube_count, :3]
        vak = {}
        for t, durum, u in self.vakum_log:
            vak.setdefault(u, [None, None])[0 if durum == "AÇIK" else 1] = t
        dur = {u: (b, e) for u, b, e in self.durus_log}
        out = []
        for i, (p, u) in enumerate(zip(bq, self.urunler)):
            yer = self._yer(p)
            b, e = dur.get(i, (None, None))
            if b is not None and e is None:
                e = round(self.sim_time, 2)
            out.append(dict(kaynak=u["ad"], kategori=u["kategori"], karar=u["karar"], varis=yer,
                            dogru=yer == self.BEKLENEN[u["karar"]],
                            vakum_acik=vak.get(i, [None, None])[0], vakum_kapali=vak.get(i, [None, None])[1],
                            durus_s=round(e - b, 2) if b is not None else 0.0))
        return out

    def ozet(self):
        """Her ürünün nerede bittiğini yazdırır."""
        bq = self.state_0.body_q.numpy()[self.robot_body_count: self.robot_body_count + self.cube_count, :3]
        print(f"\nGörev adımı: {int(self.task_idx.numpy()[0])} / {self.task_counter - 1}")
        print("Vakum olayları (zaman, durum, ürün):", self.vakum_log)
        print(f"Bandın robot için durduğu süre: {self.durus_suresi:.1f} s / {self.sim_time:.1f} s")
        print("Bant duruşları (ürün, başladı, bitti):", [tuple(d) for d in self.durus_log])
        for i, (p, u) in enumerate(zip(bq, self.urunler)):
            yer = self._yer(p)
            dogru = yer == self.BEKLENEN[u["karar"]]
            print(f"ürün {i} {u['ad']:<20} {u['karar']:<16} -> {yer:<16} x={p[0]:+.2f} y={p[1]:+.2f} z={p[2]:.2f} "
                  f"{'✓' if dogru else '✗'}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        newton.examples.add_mujoco_contacts_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument("--verbose", action="store_true")
        parser.add_argument("--conveyor-speed", type=float, default=0.18)
        parser.add_argument("--task-time", type=float, default=0.35)
        parser.add_argument("--grasp-time", type=float, default=0.35)
        return parser


# ---------------------------------------------------------------------------
# 4d: tüm ürünleri partiler halinde ayıklama
# ---------------------------------------------------------------------------
def partilere_bol(satirlar, parti_boyu=6, bolge_kapasitesi=3, tohum=42):
    """Ürünleri partilere böler: her partide en fazla parti_boyu ürün,
    en fazla bolge_kapasitesi ret ve bolge_kapasitesi kalite sorumlusu ürünü olur."""
    import math
    ret = [r for r in satirlar if r["karar"] == "ret"]
    kal = [r for r in satirlar if r["karar"] == "kalite_sorumlusu"]
    kab = [r for r in satirlar if r["karar"] == "kabul"]
    n = max(math.ceil(len(satirlar) / parti_boyu), math.ceil(len(ret) / bolge_kapasitesi),
            math.ceil(len(kal) / bolge_kapasitesi), 1)
    partiler = [[] for _ in range(n)]
    k = 0
    for liste in (ret, kal, kab):                 # sırayla dağıt: her partiye dengeli
        for r in liste:
            partiler[k % n].append(r)
            k += 1
    rng = np.random.default_rng(tohum)
    return [[p[j] for j in rng.permutation(len(p))] for p in partiler if p]   # bantta karışık sıra


def _tani(ist):
    """Robot nerede takıldı: görev, ürün, hedefe uzaklık, eklem açıları."""
    gi = int(ist.task_idx.numpy()[0])
    gorev = TaskType(int(ist.task_schedule.numpy()[gi])).name
    urun = int(ist.task_object.numpy()[gi]) - ist.robot_body_count
    ee = ist.state_0.body_q.numpy()[ist.ee_index]
    hedef = ist.ee_pos_target.numpy()[0]
    hq = ist.ee_rot_target.numpy()[0]
    aci = np.degrees((R.from_quat(ee[3:7]) * R.from_quat(hq).inv()).magnitude())
    eklem = np.round(np.degrees(ist.state_0.joint_q.numpy()[:7])).astype(int).tolist()
    ad = ist.urunler[urun]["ad"] if 0 <= urun < len(ist.urunler) else "-"
    return (f"görev {gi}/{ist.task_counter - 1} {gorev}, ürün {urun} ({ad}), "
            f"konum farkı {100 * np.linalg.norm(ee[:3] - hedef):.1f} cm, açı farkı {aci:.1f}°, eklemler {eklem}")


def hatti_calistir(satirlar, args, aci=45.0, parti_boyu=6, max_sure=60.0, gorunum_olustur=None,
                   kare_cagir=None, mesh_klasoru="test_urunler_hizali", sadece=None):
    """Tüm ürünleri partiler halinde ayıklar. Her ürün için kayıt (dict) listesi döndürür.
    gorunum_olustur: her parti için görüntüleyici üreten fonksiyon (video için), yoksa ViewerNull.
    kare_cagir(ist, adim): her adımda çağrılır (video karesi almak için)."""
    partiler = partilere_bol(satirlar, parti_boyu)
    print(f"{len(satirlar)} ürün -> {len(partiler)} parti")
    kayit, t0 = [], 0.0
    for pi, parti in enumerate(partiler, 1):
        if sadece and pi not in sadece:
            continue
        urunler = [dict(ad=r["kaynak"], kategori=r["kategori"], karar=r["karar"],
                        mesh_path=f"{mesh_klasoru}/{r['kategori']}/{r['kaynak']}.obj") for r in parti]
        gorunum = gorunum_olustur() if gorunum_olustur else newton.viewer.ViewerNull()
        ist = AyiklamaIstasyonu(gorunum, args, urunler, aci=aci)
        ist.sessiz = True
        adim = 0
        while ist.sim_time < max_sure:
            ist.step()
            adim += 1
            if kare_cagir:
                kare_cagir(ist, adim)
            if adim % 30 == 0 and ist.bitti_mi():
                break
        zaman_asimi = not ist.bitti_mi()
        sonuc = ist.sonuclar()
        for s in sonuc:
            s["parti"] = pi
            s["hat_zamani_s"] = round(t0 + s["vakum_kapali"], 2) if s["vakum_kapali"] is not None else None
        kayit += sonuc
        dogru = sum(s["dogru"] for s in sonuc)
        print(f"Parti {pi}/{len(partiler)}: {len(parti)} ürün "
              f"(ret {sum(s['karar'] == 'ret' for s in sonuc)}, kalite {sum(s['karar'] == 'kalite_sorumlusu' for s in sonuc)}, "
              f"kabul {sum(s['karar'] == 'kabul' for s in sonuc)}) -> {dogru}/{len(parti)} doğru, "
              f"süre {ist.sim_time:.1f} s, bant duruşu {ist.durus_suresi:.1f} s")
        if zaman_asimi:
            print("   ZAMAN AŞIMI ->", _tani(ist))
            for s in sonuc:
                if not s["dogru"]:
                    print(f"   yanlış yerde: {s['kaynak']} ({s['karar']}) -> {s['varis']}")
        t0 += ist.sim_time
    toplam_durus = sum(s["durus_s"] for s in kayit)
    print(f"\nToplam: {sum(s['dogru'] for s in kayit)}/{len(kayit)} doğru | hat süresi {t0:.1f} s | "
          f"bant duruşu {toplam_durus:.1f} s | {60 * len(kayit) / max(t0, 1e-6):.1f} ürün/dakika")
    return kayit
