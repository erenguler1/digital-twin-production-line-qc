# İstasyon 1: dairesel bant + 3B tarama kapısı (Newton XPBD).
# newton_hat.ipynb'deki "1. Hat ve tarama" hücresinin modül hali; video için görüntü desteği eklendi.
# Ürünler gri gelir, tarama kapısından (açı 0) geçerken gerçek kararlarının rengine döner.
import math

import numpy as np
import trimesh
import warp as wp

import newton
import newton.examples.basic.example_basic_conveyor as conv

KARAR_RENK = {
    "kabul": (0.18, 0.85, 0.28),             # yeşil
    "kalite_sorumlusu": (0.96, 0.62, 0.10),  # turuncu
    "ret": (0.92, 0.15, 0.15),               # kırmızı
}
GRI = (0.80, 0.80, 0.80)

TARGET_SIZE = 0.22                            # ürünün en uzun kenarı en fazla [m]
FPS, SUBSTEPS = 100, 10
BELT_RAMP = 2.0                               # bant bu sürede yavaşça tam hıza çıkar [s]
DROP_GAP = 0.005                              # ürünlerin banda bırakıldığı yükseklik [m]
ARALIK = 0.45                                 # ürünler arası açı [rad]


@wp.kernel
def belt_with_ramp(q_start: int, qd_start: int, sim_time: wp.array[wp.float32], w: float, ramp: float,
                   joint_q: wp.array[wp.float32], joint_qd: wp.array[wp.float32]):
    t = sim_time[0]
    if t < ramp:
        joint_q[q_start] = 0.5 * w / ramp * t * t
        joint_qd[qd_start] = w * t / ramp
    else:
        joint_q[q_start] = 0.5 * w * ramp + w * (t - ramp)
        joint_qd[qd_start] = w


def load_product(path, max_diam):
    m = trimesh.load(path, force="mesh")
    m.apply_translation(-m.bounds.mean(axis=0))
    ex, ey, ez = m.extents
    m.apply_scale(min(TARGET_SIZE / m.extents.max(), max_diam / max(ex, ey)))
    return m


class TaramaIstasyonu:
    """urunler: [{"ad", "kategori", "karar", "mesh_path"}, ...] (banda giriş sırası)"""

    def __init__(self, viewer, urunler):
        self.viewer = viewer
        self.urunler = urunler
        self.frame_dt = 1.0 / FPS
        self.sim_time = 0.0
        self.taranan = []                     # tarama sırasıyla ürün indeksleri
        max_diam = 0.8 * 2 * conv.BELT_HALF_WIDTH

        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        belt_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=1.2, collision_group=conv.BELT_COLLISION_GROUP)
        rail_cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, collision_group=conv.RAIL_COLLISION_GROUP)
        r_in = conv.BELT_RING_RADIUS - conv.BELT_HALF_WIDTH
        r_out = conv.BELT_RING_RADIUS + conv.BELT_HALF_WIDTH
        belt_mesh = conv.create_annular_prism_mesh(r_in, r_out, -conv.BELT_HALF_THICKNESS, conv.BELT_HALF_THICKNESS,
                                                   conv.BELT_MESH_SEGMENTS, color=(0.09, 0.09, 0.09),
                                                   roughness=0.94, metallic=0.02)
        belt_mass = 15.0
        i_t = belt_mass / 12 * (3 * (r_in ** 2 + r_out ** 2) + (2 * conv.BELT_HALF_THICKNESS) ** 2)
        i_a = 0.5 * belt_mass * (r_in ** 2 + r_out ** 2)
        belt_body = builder.add_link(mass=belt_mass, inertia=wp.mat33(i_t, 0, 0, 0, i_t, 0, 0, 0, i_a),
                                     is_kinematic=True, label="bant")
        belt_shape = builder.add_shape_mesh(belt_body, mesh=belt_mesh, cfg=belt_cfg, label="bant_mesh")
        self.belt_joint = builder.add_joint_revolute(
            parent=-1, child=belt_body, axis=newton.Axis.Z,
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, conv.BELT_CENTER_Z), q=wp.quat_identity()), label="bant_eklemi")
        self.belt_w = conv.BELT_SPEED / conv.BELT_RING_RADIUS
        builder.joint_qd[builder.joint_qd_start[self.belt_joint]] = 0.0
        builder.add_articulation([self.belt_joint], label="bant")
        z0 = conv.BELT_HALF_THICKNESS - conv.RAIL_BASE_OVERLAP
        for ri, ro, name in ((r_in - conv.RAIL_WALL_THICKNESS, r_in, "ray_ic"),
                             (r_out, r_out + conv.RAIL_WALL_THICKNESS, "ray_dis")):
            rm = conv.create_annular_prism_mesh(ri, ro, z0, z0 + conv.RAIL_HEIGHT, conv.BELT_MESH_SEGMENTS,
                                                color=(0.66, 0.69, 0.74), roughness=0.5, metallic=0.9)
            rs = builder.add_shape_mesh(body=-1, xform=wp.transform(p=wp.vec3(0, 0, conv.BELT_CENTER_Z), q=wp.quat_identity()),
                                        mesh=rm, cfg=rail_cfg, label=name)
            builder.add_shape_collision_filter_pair(belt_shape, rs)
        builder.add_shape_collision_filter_pair(belt_shape, ground)

        # Tarama kapısı (sadece görsel): açı 0'da bandın üstünden geçen mavi kemer
        self.belt_top = conv.BELT_CENTER_Z + conv.BELT_HALF_THICKNESS
        gate_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False, density=0.0)
        h = 0.36
        for r in (r_in - 0.06, r_out + 0.06):
            builder.add_shape_box(body=-1, hx=0.02, hy=0.025, hz=0.5 * h,
                                  xform=wp.transform(wp.vec3(r, 0.0, self.belt_top + 0.5 * h), wp.quat_identity()),
                                  cfg=gate_cfg, color=[0.15, 0.45, 0.75], label="kapi_direk")
        builder.add_shape_box(body=-1, hx=0.5 * (r_out - r_in) + 0.08, hy=0.035, hz=0.025,
                              xform=wp.transform(wp.vec3(conv.BELT_RING_RADIUS, 0.0, self.belt_top + h), wp.quat_identity()),
                              cfg=gate_cfg, color=[0.10, 0.35, 0.65], label="kapi_kiris")

        # Ürünler: fizik için kendi boyutunda silindir, görüntü için gerçek mesh
        vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False, density=0.0)
        prod_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, restitution=0.0)
        self.prod_bodies, self.mesh_shapes = [], []
        for j, u in enumerate(urunler):
            m = load_product(u["mesh_path"], max_diam)
            radius = 0.5 * max(m.extents[0], m.extents[1])
            hh = 0.5 * m.extents[2]
            ang = -(0.4 + ARALIK * j)
            x, y = conv.BELT_RING_RADIUS * math.cos(ang), conv.BELT_RING_RADIUS * math.sin(ang)
            body = builder.add_link(xform=wp.transform(p=wp.vec3(x, y, self.belt_top + hh + DROP_GAP), q=wp.quat_identity()),
                                    mass=0.5, label=f"urun_{j}_{u['ad']}")
            cfg = prod_cfg.copy()
            cfg.collision_group = -(100 + j)
            if hasattr(cfg, "is_visible"):
                cfg.is_visible = False                 # fizik silindiri görünmesin, sadece mesh
            builder.add_shape_cylinder(body, radius=radius, half_height=hh, cfg=cfg)
            vm = newton.Mesh(vertices=m.vertices.astype(np.float32), indices=m.faces.astype(np.int32).flatten(),
                             compute_inertia=False)
            self.mesh_shapes.append(builder.shape_count)
            builder.add_shape_mesh(body, mesh=vm, cfg=vis_cfg, color=list(GRI), label=f"urun_{j}_{u['ad']}_mesh")
            builder.add_articulation([builder.add_joint_free(body)], label=f"urun_{j}")
            self.prod_bodies.append(body)

        builder.color()
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverXPBD(self.model)
        self.s0, self.s1, self.ctrl = self.model.state(), self.model.state(), self.model.control()
        self.pipe = newton.CollisionPipeline(self.model)
        self.contacts = self.pipe.contacts()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.s0)
        self.q_st = int(self.model.joint_q_start.numpy()[self.belt_joint])
        self.qd_st = int(self.model.joint_qd_start.numpy()[self.belt_joint])
        self.t_wp = wp.zeros(1, dtype=wp.float32, device=self.model.device)
        self.sim_dt = 1.0 / FPS / SUBSTEPS
        self.prev_ang = [None] * len(self.prod_bodies)
        self.viewer.set_model(self.model)

    def step(self):
        for _ in range(SUBSTEPS):
            self.s0.clear_forces()
            wp.launch(belt_with_ramp, dim=1, inputs=[self.q_st, self.qd_st, self.t_wp, self.belt_w, BELT_RAMP],
                      outputs=[self.s0.joint_q, self.s0.joint_qd], device=self.model.device)
            newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0,
                           body_flag_filter=newton.BodyFlags.KINEMATIC)
            self.pipe.collide(self.s0, self.contacts)
            self.solver.step(self.s0, self.s1, self.ctrl, self.contacts, self.sim_dt)
            self.s0, self.s1 = self.s1, self.s0
            wp.launch(conv.advance_time, dim=1, inputs=[self.t_wp, self.sim_dt], device=self.model.device)
        self.sim_time += self.frame_dt
        self._tarama_kapisi()

    def _tarama_kapisi(self):
        bq = self.s0.body_q.numpy()
        for j, b in enumerate(self.prod_bodies):
            a = math.atan2(bq[b][1], bq[b][0])
            if self.prev_ang[j] is not None and self.prev_ang[j] < 0 <= a and j not in self.taranan:
                self.taranan.append(j)
                renk = KARAR_RENK.get(self.urunler[j]["karar"], GRI)
                if hasattr(self.model, "shape_color"):
                    s = self.mesh_shapes[j]
                    self.model.shape_color[s: s + 1].fill_(wp.vec3(*renk))
            self.prev_ang[j] = a

    def bitti_mi(self):
        return len(self.taranan) == len(self.urunler)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.s0)
        self.viewer.end_frame()

    def tarama_noktasi(self):
        """Kameranın bakacağı nokta: tarama kapısının altı."""
        return (conv.BELT_RING_RADIUS, 0.0, self.belt_top)
