import dataclasses
import weakref
from pathlib import Path
import queue

import imgui
import lietorch
import torch
import moderngl
import moderngl_window as mglw
import numpy as np
from in3d.camera import Camera, ProjectionMatrix, lookat
from in3d.pose_utils import translation_matrix
from in3d.color import hex2rgba
from in3d.geometry import Axis
from in3d.viewport_window import ViewportWindow
from in3d.window import WindowEvents
from in3d.image import Image
from moderngl_window import resources
from moderngl_window.timers.clock import Timer

from mast3r_slam.frame import Mode
from mast3r_slam.geometry import get_pixel_coords
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.visualization_utils import (
    Frustums,
    Lines,
    depth2rgb,
    image_with_text,
)
from mast3r_slam.config import load_config, config, set_global_config
from scipy.spatial import cKDTree

@dataclasses.dataclass
class WindowMsg:
    is_terminated: bool = False
    is_paused: bool = False
    next: bool = False
    C_conf_threshold: float = 1.5


class Window(WindowEvents):
    title = "MUSTAR: MUlti-stage Surgical Transformation And Registration"
    window_size = (1960, 1080)

    def __init__(self, states, keyframes, main2viz, viz2main, **kwargs):
        super().__init__(**kwargs)
        self.ctx.gc_mode = "auto"
        # bit hacky, but detect whether user is using 4k monitor
        self.scale = 1.0
        if self.wnd.buffer_size[0] > 2560:
            self.set_font_scale(2.0)
            self.scale = 2
        self.clear = hex2rgba("#1E2326", alpha=1)
        resources.register_dir((Path(__file__).parent.parent / "resources").resolve())

        self.line_prog = self.load_program("programs/lines.glsl")
        self.surfelmap_prog = self.load_program("programs/surfelmap.glsl")
        self.trianglemap_prog = self.load_program("programs/trianglemap.glsl")
        self.pointmap_prog = self.surfelmap_prog

        width, height = self.wnd.size
        self.camera = Camera(
            ProjectionMatrix(width, height, 60, width // 2, height // 2, 0.05, 100),
            lookat(np.array([2, 2, 2]), np.array([0, 0, 0]), np.array([0, 1, 0])),
        )
        self.axis = Axis(self.line_prog, 0.1, 3 * self.scale)
        self.frustums = Frustums(self.line_prog)
        self.lines = Lines(self.line_prog)

        self.viewport = ViewportWindow("Scene", self.camera)
        self.state = WindowMsg()
        self.keyframes = keyframes
        self.states = states

        self.show_all = True
        self.show_keyframe_edges = True
        self.culling = True
        self.follow_cam = True

        self.depth_bias = 0.001

        self.frustum_scale = 0.05

        self.dP_dz = None

        self.line_thickness = 3
        self.show_keyframe = True
        self.show_curr_pointmap = True
        self.show_axis = True

        self.textures = dict()
        self.mtime = self.pointmap_prog.extra["meta"].resolved_path.stat().st_mtime
        self.curr_img, self.kf_img = Image(), Image()
        self.curr_img_np, self.kf_img_np = None, None

        self.main2viz = main2viz
        self.viz2main = viz2main
        
        self.scaleFac = 0.5
        
        self.registration_loss = kwargs.get("registration_loss", 0)
        
        # Add new attributes for toggling the point clouds
        self.show_static_pcd = True  # Show static_pcd by default
        self.show_pre_static_pcd = True  # Show pre_static_pcd by default
        
        # Attribute for controlling the pre_static point size.
        self.pre_static_point_size = 4.0  # Set the default value (adjust as needed)
        # Attribute for controlling the static point size.
        self.static_point_size = 4.0  # Set the default value (adjust as needed)
        
        self.current_pointmap_mode = "Heatmap"  # Default mode; change to "Image Texture" to use the other mode.

        # --- NEW: Alpha for the current point map ---
        self.curr_pointmap_alpha = 1.0 # Default to fully opaque


        # -------------------------------
        # Initialize Static Point Cloud
        # -------------------------------
        # If a static point cloud object is provided via the "static_pcd" keyword argument,
        # set up its buffer, shader, and VAO.
        self.static_pcd = kwargs.get("static_pcd", None)
        if self.static_pcd is not None:
            # Load the dedicated shader for the static point cloud.
            # --- UPDATED: Load separate vertex and fragment shaders ---
            self.static_program = self.load_program(
                vertex_shader="programs/pointmarker_vertex.glsl",
                fragment_shader="programs/pointmarker_fragment.glsl"
            )
            # Assume self.static_pcd.point_cloud is a dict with keys "points" and "colors"
            points = self.static_pcd.point_cloud["points"]  # (N, 3)
            colors = self.static_pcd.point_cloud["colors"]  # (N, 3), values in [0, 1]
            # Interleave positions and colors: [x, y, z, r, g, b] for each vertex.
            static_data = np.hstack((points, colors)).astype(np.float32)
            # Create a buffer with the interleaved data.
            self.static_vbo = self.ctx.buffer(static_data.tobytes())
            # Create a VAO that maps the buffer to attributes "in_vert" and "in_color"
            self.static_vao = self.ctx.vertex_array(
                self.static_program,
                [(self.static_vbo, "3f 3f", "in_vert", "in_color")]
            )
            self.static_alpha = 1.0 # Initial alpha for static pcd
            
        # -------------------------------
        # ADD: Initialize Preoperative Static Point Cloud
        # -------------------------------
        self.pre_static_pcd = kwargs.get("pre_static_pcd", None)
        if self.pre_static_pcd is not None:
            # You can reuse the same shader or load a dedicated one.
            # --- UPDATED: Load separate vertex and fragment shaders for pre_static pcd ---
            self.pre_static_program = self.load_program(
                vertex_shader="programs/pointmarker_vertex.glsl",
                fragment_shader="programs/pointmarker_fragment.glsl"
            )
            points = self.pre_static_pcd.point_cloud["points"]  # (N, 3)
            # Preoperative point cloud may not have colors—if so, assign a default color.
            colors = self.pre_static_pcd.point_cloud.get("colors")
            if colors is None:
                # Create a constant color (e.g., gray) for all points.
                colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.5
            pre_static_data = np.hstack((points, colors)).astype(np.float32)
            self.pre_static_vbo = self.ctx.buffer(pre_static_data.tobytes())
            self.pre_static_vao = self.ctx.vertex_array(
                self.pre_static_program,
                [(self.pre_static_vbo, "3f 3f", "in_vert", "in_color")]
            )
            self.pre_static_alpha = 1.0 # Initial alpha for pre_static pcd

    def render(self, t: float, frametime: float):
        # --- NEW: process messages from main process (update point clouds & loss) ---
        while True:
            try:
                msg = self.main2viz.get_nowait()
            except queue.Empty:
                break

            # Expect messages of the form: (command_str, payload_dict_or_value)
            if not isinstance(msg, tuple) or len(msg) != 2:
                continue

            cmd, payload = msg

            if cmd == "update_static":
                # payload: {"points": np.ndarray, "colors": np.ndarray or None}
                if self.static_pcd is not None and isinstance(payload, dict):
                    points = np.asarray(payload.get("points"), dtype=np.float32)
                    colors = payload.get("colors", None)
                    if colors is not None:
                        colors = np.asarray(colors, dtype=np.float32)
                        if colors.shape[0] != points.shape[0]:
                            # Fallback: regenerate colors if shape mismatch
                            colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.8
                    else:
                        colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.8

                    self.static_pcd.point_cloud["points"] = points
                    self.static_pcd.point_cloud["colors"] = colors
                    # Rebuild GPU buffers / VAO for static cloud
                    self.update_static_pointcloud()

            elif cmd == "update_pre_static":
                # payload: {"points": np.ndarray, "colors": np.ndarray or None}
                if self.pre_static_pcd is not None and isinstance(payload, dict):
                    points = np.asarray(payload.get("points"), dtype=np.float32)
                    colors = payload.get("colors", None)
                    if colors is not None:
                        colors = np.asarray(colors, dtype=np.float32)
                        if colors.shape[0] != points.shape[0]:
                            # Fallback: regenerate colors if shape mismatch
                            colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.5
                    else:
                        # Default grey if no colors provided
                        colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.5

                    self.pre_static_pcd.point_cloud["points"] = points
                    self.pre_static_pcd.point_cloud["colors"] = colors
                    # Rebuild GPU buffers / VAO for pre-op cloud
                    self.update_pre_static_pointcloud()

            elif cmd == "update_registration_loss":
                # payload: scalar (float)
                try:
                    self.registration_loss = float(payload)
                except (TypeError, ValueError):
                    pass
        # --- END NEW MESSAGE HANDLING BLOCK ---

        self.viewport.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        if self.culling:
            self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.clear(*self.clear)

        # --- Enable Blending for transparency ---
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # -------------------------------
        # Render the Preoperative Static Point Cloud (render potentially more opaque first)
        # -------------------------------
        if self.show_pre_static_pcd and hasattr(self, "pre_static_vao"):
            # Ensure depth write is enabled for this (potentially more opaque) layer
            self.ctx.depth_mask = True  # This is the default, but good to be explicit
            self.ctx.point_size = self.pre_static_point_size
            self.pre_static_program["m_camera"].write(self.camera.gl_matrix())
            self.pre_static_program["m_model"].write(np.eye(4, dtype=np.float32))
            self.pre_static_program["m_proj"].write(self.camera.proj_mat.gl_matrix())
            # --- Pass the u_alpha uniform ---
            self.pre_static_program["u_alpha"].value = self.pre_static_alpha
            self.pre_static_vao.render(mode=moderngl.POINTS)

        # -------------------------------
        # Render the Static Point Cloud (render transparent objects after)
        # -------------------------------
        if self.show_static_pcd and hasattr(self, "static_vao"):
            # Disable depth write for the transparent static point cloud
            self.ctx.depth_mask = False
            self.ctx.point_size = self.static_point_size
            # Set the uniforms for the static point cloud shader.
            self.static_program["m_camera"].write(self.camera.gl_matrix())
            # Use the identity matrix for the model transform.
            self.static_program["m_model"].write(np.eye(4, dtype=np.float32))
            self.static_program["m_proj"].write(self.camera.proj_mat.gl_matrix())
            # --- Pass the u_alpha uniform ---
            self.static_program["u_alpha"].value = self.static_alpha
            # Render the static point cloud as points.
            self.static_vao.render(mode=moderngl.POINTS)

        # Re-enable depth write for subsequent opaque objects if necessary
        self.ctx.depth_mask = True

        self.ctx.point_size = 2
        if self.show_axis:
            self.axis.render(self.camera)

        curr_frame = self.states.get_frame()
        h, w = curr_frame.img_shape.flatten()
        self.frustums.make_frustum(h, w)

        self.curr_img_np = curr_frame.uimg.numpy()
        self.curr_img.write(self.curr_img_np)

        cam_T_WC = as_SE3(curr_frame.T_WC).cpu()
        if self.follow_cam:
            T_WC = cam_T_WC.matrix().numpy().astype(
                dtype=np.float32
            ) @ translation_matrix(np.array([0, 0, -2], dtype=np.float32))
            self.camera.follow_cam(np.linalg.inv(T_WC))
        else:
            self.camera.unfollow_cam()
        self.frustums.add(
            cam_T_WC,
            scale=self.frustum_scale,
            color=[0, 1, 0, 1],
            thickness=self.line_thickness * self.scale,
        )

        with self.keyframes.lock:
            N_keyframes = len(self.keyframes)

        # --- Combined Loop for Keyframes ---
        for kf_idx in range(N_keyframes):
            keyframe = self.keyframes[kf_idx]
            h, w = keyframe.img_shape.flatten()

            # --- Ensure texture exists or update if needed ---
            texture_needs_update = False
            if keyframe.frame_id not in self.textures:
                print(f"Creating new texture for keyframe: {keyframe.frame_id}")
                ptex = self.ctx.texture((w, h), 3, dtype="f4", alignment=4)
                ctex = self.ctx.texture((w, h), 1, dtype="f4", alignment=4)
                itex = self.ctx.texture((w, h), 3, dtype="f4", alignment=4)
                self.textures[keyframe.frame_id] = ptex, ctex, itex
                # Write initial image texture data upon creation
                itex.write(keyframe.uimg.numpy().astype(np.float32).tobytes())
                texture_needs_update = True  # Mark that point/conf data needs writing

            # For simplicity: always update textures
            texture_needs_update = True

            # Get textures (either newly created or existing)
            ptex, ctex, itex = self.textures[keyframe.frame_id]

            # Update point (X) and confidence (C) data if needed
            if texture_needs_update:
                X = self.frame_X(keyframe)
                C = keyframe.get_average_conf().cpu().numpy().astype(np.float32)
                ptex.write(X.tobytes())
                ctex.write(C.tobytes())

            # Update kf_img display for the last keyframe
            if kf_idx == N_keyframes - 1:
                self.kf_img_np = keyframe.uimg.numpy()
                self.kf_img.write(self.kf_img_np)

            # Render frustum for the keyframe
            color = [1, 0, 0, 1]
            if self.show_keyframe:
                self.frustums.add(
                    as_SE3(keyframe.T_WC.cpu()),
                    scale=self.frustum_scale,
                    color=color,
                    thickness=self.line_thickness * self.scale,
                )

            # Render pointmap for the keyframe
            if self.show_all:
                self.render_pointmap(keyframe.T_WC.cpu(), w, h, ptex, ctex, itex)
        # --- End Combined Loop ---

        if self.show_keyframe_edges:
            with self.states.lock:
                ii = torch.tensor(self.states.edges_ii, dtype=torch.long)
                jj = torch.tensor(self.states.edges_jj, dtype=torch.long)
                if ii.numel() > 0 and jj.numel() > 0:
                    T_WCi = lietorch.Sim3(self.keyframes.T_WC[ii, 0])
                    T_WCj = lietorch.Sim3(self.keyframes.T_WC[jj, 0])
            if ii.numel() > 0 and jj.numel() > 0:
                t_WCi = T_WCi.matrix()[:, :3, 3].cpu().numpy()
                t_WCj = T_WCj.matrix()[:, :3, 3].cpu().numpy()
                self.lines.add(
                    t_WCi,
                    t_WCj,
                    thickness=int(self.line_thickness * self.scale),
                    color=[0, 1, 0, 1],
                )

        if self.show_curr_pointmap and self.states.get_mode() != Mode.INIT:
            if config["use_calib"]:
                curr_frame.K = self.keyframes.get_intrinsics()
            h, w = curr_frame.img_shape.flatten()
            X = self.frame_X(curr_frame)
            C = curr_frame.C.cpu().numpy().astype(np.float32)
            if "curr" not in self.textures:
                ptex = self.ctx.texture((w, h), 3, dtype="f4", alignment=4)
                ctex = self.ctx.texture((w, h), 1, dtype="f4", alignment=4)
                itex = self.ctx.texture((w, h), 3, dtype="f4", alignment=4)
                self.textures["curr"] = ptex, ctex, itex
            ptex, ctex, itex = self.textures["curr"]
            ptex.write(X.tobytes())
            ctex.write(C.tobytes())

            # Choose between heatmap and image texture based on mode.
            if self.current_pointmap_mode == "Heatmap":
                itex.write(depth2rgb(X[..., -1], colormap="turbo"))
            elif self.current_pointmap_mode == "Image Texture":
                itex.write(curr_frame.uimg.numpy().astype(np.float32).tobytes())

            self.render_pointmap(
                curr_frame.T_WC.cpu(),
                w,
                h,
                ptex,
                ctex,
                itex,
                use_img=True,
                depth_bias=int(self.depth_bias),
                alpha=self.curr_pointmap_alpha,
            )

        self.lines.render(self.camera)
        self.frustums.render(self.camera)
        self.render_ui()


    def render_ui(self):
        self.wnd.use()
        imgui.new_frame()

        io = imgui.get_io()
        # get window size and full screen
        window_size = io.display_size
        imgui.set_next_window_size(window_size[0], window_size[1])
        imgui.set_next_window_position(0, 0)
        self.viewport.render()

        imgui.set_next_window_size(
            window_size[0] / 4, 15 * window_size[1] / 16, imgui.FIRST_USE_EVER
        )
        imgui.set_next_window_position(
            32 * self.scale, 32 * self.scale, imgui.FIRST_USE_EVER
        )
        imgui.set_next_window_focus()
        imgui.begin("GUI", flags=imgui.WINDOW_ALWAYS_VERTICAL_SCROLLBAR)
        # Display the registration loss value.
        imgui.text("Registration Loss: {:.4f}".format(self.registration_loss))
        # Determine the color based on the registration loss threshold.
        if self.registration_loss < 0.02:
            loss_color = (0.0, 1.0, 0.0, 0.5)  # Green: RGBA
            overlay_text = ""
        else:
            loss_color = (1.0, 0.0, 0.0, 1.0)  # Red: RGBA
            overlay_text = "Registration Degraded"
            
        # Optionally, normalize the loss into a fraction if you have an upper bound (for example, 1.0).
        # Adjust the denominator as needed based on the expected maximum loss.
        # progress_fraction = min(self.registration_loss / 1.0, 0.02)
        progress_fraction = 1.0
        
        # Push the color style for the progress bar.
        imgui.push_style_color(imgui.COLOR_PLOT_HISTOGRAM, *loss_color)
        
        # The overlay text shows the exact loss value.
        imgui.progress_bar(progress_fraction, size=(200, 20), overlay=overlay_text)
        
        # Pop the style color to revert to defaults.
        imgui.pop_style_color()
        
        new_state = WindowMsg()
        _, new_state.is_paused = imgui.checkbox("pause", self.state.is_paused)

        imgui.spacing()
        _, new_state.C_conf_threshold = imgui.slider_float(
            "C_conf_threshold", self.state.C_conf_threshold, 0, 10
        )

        imgui.spacing()
        
        # Checkboxes for point cloud visibility
        _, self.show_static_pcd = imgui.checkbox("Show SfM point cloud", self.show_static_pcd)
        _, self.show_pre_static_pcd = imgui.checkbox("Show preoperative point cloud", self.show_pre_static_pcd)
        imgui.spacing()
        
          # New option: Choose current point map display mode.
        imgui.text("Current Point Map Display Mode")
        current_modes = ["Heatmap", "Image Texture"]
        # Determine the currently selected mode index.
        current_mode_index = current_modes.index(self.current_pointmap_mode)
        for i, mode in enumerate(current_modes):
            if imgui.radio_button(mode, current_mode_index == i):
                current_mode_index = i
        self.current_pointmap_mode = current_modes[current_mode_index]
        imgui.spacing()
        
        # --- SLIDER for static_point_size ---
        changed, self.static_point_size = imgui.slider_float(
            "SfM Point Size", self.static_point_size, 1.0, 10.0
        )
        imgui.spacing()

        # --- SLIDER for pre_static_point_size ---
        changed, self.pre_static_point_size = imgui.slider_float(
            "PreOp Point Size", self.pre_static_point_size, 1.0, 10.0
        )
        imgui.spacing()

        # --- NEW SLIDERS for point cloud alpha values ---
        if hasattr(self, 'static_alpha'):
            _, self.static_alpha = imgui.slider_float("SfM Alpha", self.static_alpha, 0.0, 1.0)
        if hasattr(self, 'pre_static_alpha'):
            _, self.pre_static_alpha = imgui.slider_float("PreOp Alpha", self.pre_static_alpha, 0.0, 1.0)
        
        # --- NEW SLIDER for current point map alpha ---
        _, self.curr_pointmap_alpha = imgui.slider_float("Current Point Cloud Alpha", self.curr_pointmap_alpha, 0.0, 1.0)
        imgui.spacing()


        _, self.show_all = imgui.checkbox("show all", self.show_all)
        imgui.same_line()
        _, self.follow_cam = imgui.checkbox("follow cam", self.follow_cam)

        imgui.spacing()
        shader_options = [
            "surfelmap.glsl",
            "trianglemap.glsl",
        ]
        current_shader = shader_options.index(
            self.pointmap_prog.extra["meta"].resolved_path.name
        )

        for i, shader in enumerate(shader_options):
            if imgui.radio_button(shader, current_shader == i):
                current_shader = i

        selected_shader = shader_options[current_shader]
        if selected_shader != self.pointmap_prog.extra["meta"].resolved_path.name:
            self.pointmap_prog = self.load_program(f"programs/{selected_shader}")

        imgui.spacing()

        _, self.show_keyframe_edges = imgui.checkbox(
            "show_keyframe_edges", self.show_keyframe_edges
        )
        imgui.spacing()

        _, self.pointmap_prog["show_normal"].value = imgui.checkbox(
            "show_normal", self.pointmap_prog["show_normal"].value
        )
        imgui.same_line()
        _, self.culling = imgui.checkbox("culling", self.culling)
        if "radius" in self.pointmap_prog:
            _, self.pointmap_prog["radius"].value = imgui.drag_float(
                "radius",
                self.pointmap_prog["radius"].value,
                0.0001,
                min_value=0.0,
                max_value=0.1,
            )
        if "slant_threshold" in self.pointmap_prog:
            _, self.pointmap_prog["slant_threshold"].value = imgui.drag_float(
                "slant_threshold",
                self.pointmap_prog["slant_threshold"].value,
                0.1,
                min_value=0.0,
                max_value=1.0,
            )
        _, self.show_keyframe = imgui.checkbox("show_keyframe", self.show_keyframe)
        _, self.show_curr_pointmap = imgui.checkbox(
            "show_curr_pointmap", self.show_curr_pointmap
        )
        _, self.show_axis = imgui.checkbox("show_axis", self.show_axis)
        _, self.line_thickness = imgui.drag_float(
            "line_thickness", self.line_thickness, 0.1, 10, 0.5
        )

        _, self.frustum_scale = imgui.drag_float(
            "frustum_scale", self.frustum_scale, 0.001, 0, 0.1
        )

        imgui.spacing()

        gui_size = imgui.get_content_region_available()
        scale = gui_size[0] / self.curr_img.texture.size[0]
        scale = min(self.scale, scale)
        size = (
            self.curr_img.texture.size[0] * scale,
            self.curr_img.texture.size[1] * scale,
        )
        image_with_text(self.kf_img, size, "kf", same_line=False)
        image_with_text(self.curr_img, size, "curr", same_line=False)

        imgui.end()

        if new_state != self.state:
            self.state = new_state
            self.send_msg()

        imgui.render()
        self.imgui.render(imgui.get_draw_data())

    def send_msg(self):
        self.viz2main.put(self.state)

    # --- UPDATED render_pointmap method to accept an alpha parameter ---
    def render_pointmap(self, T_WC, w, h, ptex, ctex, itex, use_img=True, depth_bias=0, alpha=1.0):
        w, h = int(w), int(h)
        ptex.use(0)
        ctex.use(1)
        itex.use(2)
        model = T_WC.matrix().numpy().astype(np.float32).T

        vao = self.ctx.vertex_array(self.pointmap_prog, [], skip_errors=True)
        vao.program["m_camera"].write(self.camera.gl_matrix())
        vao.program["m_model"].write(model)
        vao.program["m_proj"].write(self.camera.proj_mat.gl_matrix())

        vao.program["pointmap"].value = 0
        vao.program["confs"].value = 1
        vao.program["img"].value = 2
        vao.program["width"].value = w
        vao.program["height"].value = h
        vao.program["conf_threshold"] = self.state.C_conf_threshold
        vao.program["use_img"] = use_img
        # --- Pass the alpha value to the shader if it exists ---
        if "u_alpha" in vao.program:
            vao.program["u_alpha"].value = alpha
        if "depth_bias" in self.pointmap_prog:
            vao.program["depth_bias"] = depth_bias
        vao.render(mode=moderngl.POINTS, vertices=w * h)
        vao.release()

    def frame_X(self, frame):
        if config["use_calib"]:
            Xs = frame.X_canon[None]
            if self.dP_dz is None:
                device = Xs.device
                dtype = Xs.dtype
                img_size = frame.img_shape.flatten()[:2]
                K = frame.K
                p = get_pixel_coords(
                    Xs.shape[0], img_size, device=device, dtype=dtype
                ).view(*Xs.shape[:-1], 2)
                tmp1 = (p[..., 0] - K[0, 2]) / K[0, 0]
                tmp2 = (p[..., 1] - K[1, 2]) / K[1, 1]
                self.dP_dz = torch.empty(
                    p.shape[:-1] + (3, 1), device=device, dtype=dtype
                )
                self.dP_dz[..., 0, 0] = tmp1
                self.dP_dz[..., 1, 0] = tmp2
                self.dP_dz[..., 2, 0] = 1.0
                self.dP_dz = self.dP_dz[..., 0].cpu().numpy().astype(np.float32)
            return (Xs[..., 2:3].cpu().numpy().astype(np.float32) * self.dP_dz)[0]

        return frame.X_canon.cpu().numpy().astype(np.float32)
        
    def update_static_pointcloud(self):
        if self.static_pcd is not None:
            points = self.static_pcd.point_cloud["points"]
            colors = self.static_pcd.point_cloud["colors"]
            print("Updated points shape:", points.shape)
            print("Updated colors shape:", colors.shape)
            static_data = np.hstack((points, colors)).astype(np.float32)
            print("Combined data shape:", static_data.shape)
            
            # Recreate the buffer with the updated data.
            self.static_vbo = self.ctx.buffer(static_data.tobytes())
            
            # Recreate the VAO so it uses the new buffer.
            self.static_vao = self.ctx.vertex_array(
                self.static_program,
                [(self.static_vbo, "3f 3f", "in_vert", "in_color")]
            )
            
    def update_pre_static_pointcloud(self):
        if self.pre_static_pcd is not None:
            points = self.pre_static_pcd.point_cloud["points"]
            colors = self.pre_static_pcd.point_cloud.get("colors")
            if colors is None or colors.shape[0] != points.shape[0]:
                colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.5
            pre_static_data = np.hstack((points, colors)).astype(np.float32)
            # Recreate the buffer with the updated data.
            self.pre_static_vbo = self.ctx.buffer(pre_static_data.tobytes())
            # Recreate the VAO so it uses the new buffer.
            self.pre_static_vao = self.ctx.vertex_array(
                self.pre_static_program,
                [(self.pre_static_vbo, "3f 3f", "in_vert", "in_color")]
            )


def run_visualization(cfg, states, keyframes, main2viz, viz2main, 
                    static_pcd, pre_static_pcd, registration_loss,
                    last_msg) -> None:
    set_global_config(cfg)

    config_cls = Window
    backend = "glfw"
    window_cls = mglw.get_local_window_cls(backend)

    window = window_cls(
        title=config_cls.title,
        size=config_cls.window_size,
        fullscreen=True,
        resizable=True,
        visible=True,
        gl_version=(3, 3),
        aspect_ratio=None,
        vsync=True,
        samples=4,
        cursor=True,
        backend=backend,
    )
    window.print_context_info()
    mglw.activate_context(window=window)
    window.ctx.gc_mode = "auto"
    timer = Timer()
    window_config = config_cls(
        states=states,
        keyframes=keyframes,
        main2viz=main2viz,
        viz2main=viz2main,
        ctx=window.ctx,
        wnd=window,
        timer=timer,
        static_pcd=static_pcd,
        pre_static_pcd=pre_static_pcd,
        registration_loss=registration_loss,
    )
    # Avoid the event assigning in the property setter for now
    # We want the even assigning to happen in WindowConfig.__init__
    # so users are free to assign them in their own __init__.
    window._config = weakref.ref(window_config)

    # Swap buffers once before staring the main loop.
    # This can trigged additional resize events reporting
    # a more accurate buffer size
    window.swap_buffers()
    window.set_default_viewport()
    last_buf_w, last_buf_h = window.buffer_size  # << track framebuffer size

    timer.start()

    while not window.is_closing:
        current_time, delta = timer.next_frame()
        
        # --- viewport upkeep (handles DPI and resizes) ---
        buf_w, buf_h = window.buffer_size
        if (buf_w, buf_h) != (last_buf_w, last_buf_h):
            window.set_default_viewport()
            last_buf_w, last_buf_h = buf_w, buf_h
        # -------------------------------------------------

        if window_config.clear_color is not None:
            window.clear(*window_config.clear_color)

        # Always bind the window framebuffer before calling render
        window.use()

        window.render(current_time, delta)
        if not window.is_closing:
            window.swap_buffers()

    state = window_config.state
    window.destroy()
    state.is_terminated = True
    viz2main.put(state)