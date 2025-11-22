import sys
import ctypes
import os
import glob
import glfw
import numpy as np
import open3d as o3d
from OpenGL.GL import *
import imgui
from imgui.integrations.glfw import GlfwRenderer
from plyfile import PlyData, PlyElement

def key_callback(win, key, scancode, action, mods):
    # Don't steal keys from ImGui text inputs
    if imgui.get_io().want_capture_keyboard:
        return
    if action == glfw.PRESS and key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
        glfw.set_window_should_close(win, True)

# --- Shader loading ---------------------------------------------------------
def load_shader(source_path, define):
    """
    Loads, compiles, and returns an OpenGL shader.
    Args:
        source_path (str): Path to the shader file.
        define (str): A preprocessor define (e.g., 'VERTEX_SHADER' or 'FRAGMENT_SHADER').
    Returns:
        int: The compiled shader ID.
    Raises:
        RuntimeError: If shader compilation fails.
    """
    with open(source_path, 'r') as f:
        src = f.read()

    shader_type = GL_VERTEX_SHADER if define == 'VERTEX_SHADER' else GL_FRAGMENT_SHADER
    shader = glCreateShader(shader_type)
    glShaderSource(shader, src)
    glCompileShader(shader)
    if glGetShaderiv(shader, GL_COMPILE_STATUS) != GL_TRUE:
        err = glGetShaderInfoLog(shader).decode()
        raise RuntimeError(f"Shader compile error ({define}): {err}")
    return shader

# --- Ray-picking utilities -------------------------------------------------
def unproject(win_x, win_y, width, height, view, proj):
    """
    Unprojects screen coordinates to world coordinates (near and far points).
    Args:
        win_x (float): Screen X coordinate.
        win_y (float): Screen Y coordinate.
        width (int): Viewport width.
        height (int): Viewport height.
        view (np.array): 4x4 camera view matrix.
        proj (np.array): 4x4 projection matrix.
    Returns:
        tuple: (world_near (np.array), world_far (np.array)) 3D points.
    """
    x = (2.0 * win_x) / width - 1.0
    y = 1.0 - (2.0 * win_y) / height
    ndc_near = np.array([x, y, -1.0, 1.0], dtype=np.float32)
    ndc_far  = np.array([x, y,  1.0, 1.0], dtype=np.float32)
    inv = np.linalg.inv(proj @ view)
    world_near = inv.dot(ndc_near); world_near /= world_near[3]
    world_far  = inv.dot(ndc_far);  world_far  /= world_far[3]
    return world_near[:3], world_far[:3]

def pick_point(x, y, width, height, view, proj, positions, threshold=0.02):
    """
    Performs ray-picking to find the closest point in a point cloud to a screen coordinate.
    Args:
        x (float): Screen X coordinate.
        y (float): Screen Y coordinate.
        width (int): Viewport width.
        height (int): Viewport height.
        view (np.array): 4x4 camera view matrix.
        proj (np.array): 4x4 projection matrix.
        positions (np.array): Nx3 array of point positions.
        threshold (float): Maximum distance from ray to consider a point picked.
    Returns:
        int or None: Index of the picked point, or None if no point is within threshold.
    """
    origin, far_pt = unproject(x, y, width, height, view, proj)
    ray = far_pt - origin; ray /= np.linalg.norm(ray)
    v = positions - origin
    cross = np.cross(v, ray)
    dists = np.linalg.norm(cross, axis=1)
    idx = np.argmin(dists)
    return idx if dists[idx] < threshold else None

# --- Point Cloud Data Structure ---
class PointCloud:
    """
    Represents a single point cloud, managing its OpenGL buffers,
    selected points, and specific zoom level.
    """
    def __init__(self, ply_path, program_id, loc_v, loc_c, loc_alpha):
        self.ply_path = ply_path
        safe_ply_basename = os.path.basename(ply_path).replace('.', '_').replace('-', '_')
        self.output_filename = os.path.join(os.path.dirname(os.path.abspath(ply_path)), f"selected_points_{safe_ply_basename}.txt")

        # New: Define the path for the transformed PLY output
        base, ext = os.path.splitext(self.ply_path)
        # Append _transformed before the extension
        self.transformed_ply_output_path = f"{base}_transformed{ext}"

        print(f"[INIT] PointCloud for '{os.path.basename(ply_path)}' will save selected points to: {self.output_filename}")
        print(f"[INIT] Transformed point cloud will be saved to: {self.transformed_ply_output_path}")


        ply = PlyData.read(ply_path)
        v = ply['vertex']
        self.original_positions = np.vstack((v['x'], -v['y'], -v['z'])).T.astype(np.float32)
        self.positions = self.original_positions.copy()

        if all(c in v.data.dtype.names for c in ('red', 'green', 'blue')):
            self.colors = np.vstack((v['red'], v['green'], v['blue'])).T.astype(np.float32) / 255.0
            self.original_colors_raw = np.vstack((v['red'], v['green'], v['blue'])).T.astype(np.uint8) # Keep raw for PLY writing
        else:
            self.colors = np.ones_like(self.positions)
            self.original_colors_raw = (np.ones_like(self.positions) * 255).astype(np.uint8)
        self.n_points = self.positions.shape[0]

        self.program_id = program_id
        self.loc_v = loc_v
        self.loc_c = loc_c
        self.loc_alpha = loc_alpha

        self.vao_pts = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self._setup_opengl_buffers()

        self.selected_indices = []
        self.selected_points_set = set()

        self.zoom_level = 0.0
        self.point_size = 2.0
        self.alpha = 1.0 # Transparency level, 1.0 for opaque, 0.0 for fully transparent
        self.is_registered = False
        self.transform_matrix = np.eye(4, dtype=np.float32)

    def _setup_opengl_buffers(self):
        """Sets up OpenGL VAO and VBO for the point cloud data."""
        glBindVertexArray(self.vao_pts)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        data = np.hstack((self.positions, self.colors)).astype(np.float32)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
        stride = 6 * ctypes.sizeof(ctypes.c_float)
        glEnableVertexAttribArray(self.loc_v)
        glVertexAttribPointer(self.loc_v, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(self.loc_c)
        # FIXED: Use ctypes.sizeof() for the offset
        glVertexAttribPointer(self.loc_c, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * ctypes.sizeof(ctypes.c_float)))
        glBindVertexArray(0)

    def update_vbo_data(self):
        """Updates the main point cloud's VBO data (e.g., after applying a transformation)."""
        glBindVertexArray(self.vao_pts)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        data = np.hstack((self.positions, self.colors)).astype(np.float32)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_DYNAMIC_DRAW)
        stride = 6 * ctypes.sizeof(ctypes.c_float)
        glEnableVertexAttribArray(self.loc_v)
        glVertexAttribPointer(self.loc_v, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(self.loc_c)
        # FIXED: Use ctypes.sizeof() for the offset
        glVertexAttribPointer(self.loc_c, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * ctypes.sizeof(ctypes.c_float)))
        glBindVertexArray(0)

    def draw(self, base_point_size):
        """
        Draws the main point cloud. Assumes the correct shader program is already active.
        Args:
            base_point_size (float): The size to render each point.
        """
        glUniform1f(self.loc_alpha, self.alpha)

        # Disable depth writing for transparent objects
        if self.alpha < 0.99: # Use a threshold slightly less than 1.0 for "transparent"
            glDepthMask(GL_FALSE)
        else:
            glDepthMask(GL_TRUE)

        glBindVertexArray(self.vao_pts)
        glPointSize(base_point_size)
        glDrawArrays(GL_POINTS, 0, self.n_points)
        glBindVertexArray(0)

        # Always re-enable depth writing after drawing a specific point cloud.
        # This ensures subsequent objects (like markers or other opaque PCs)
        # write their depth correctly.
        glDepthMask(GL_TRUE)

        # Reset alpha uniform to opaque for any subsequent drawings that might use it
        # without explicitly setting it (e.g., markers if they don't set it themselves).
        glUniform1f(self.loc_alpha, 1.0)

    def update_marker_vbo(self, vbo_mark):
        """
        Updates the VBO used for drawing selected points (markers).
        Args:
            vbo_mark (int): The OpenGL VBO ID for markers.
        """
        pts = self.positions[self.selected_indices]
        cols = np.tile([1.0, 0.0, 0.0], (len(self.selected_indices), 1)).astype(np.float32)
        mdata = np.hstack((pts, cols))

        glBindBuffer(GL_ARRAY_BUFFER, vbo_mark)
        glBufferData(GL_ARRAY_BUFFER, mdata.nbytes, mdata, GL_DYNAMIC_DRAW)

        if mdata.nbytes > 0:
            glEnableVertexAttribArray(self.loc_v)
            glEnableVertexAttribArray(self.loc_c)
            stride = 6 * ctypes.sizeof(ctypes.c_float)
            glVertexAttribPointer(self.loc_v, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
            # FIXED: Use ctypes.sizeof() for the offset
            glVertexAttribPointer(self.loc_c, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * ctypes.sizeof(ctypes.c_float)))
        else:
            glDisableVertexAttribArray(self.loc_v)
            glDisableVertexAttribArray(self.loc_c)

        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def save_selected_points(self):
        """Saves the unique selected points to a text file."""
        print(f"[SAVE] Attempting to save points for '{os.path.basename(self.ply_path)}' to {self.output_filename}")
        if not self.selected_points_set:
            print(f"[SAVE WARNING] No points selected for '{os.path.basename(self.ply_path)}'. File will be empty.")
            # Ensure the file is created even if empty, so user knows it was attempted.
            try:
                open(self.output_filename, 'w').close()
                print(f"[SAVE SUCCESS] Created empty file for {os.path.basename(self.ply_path)} at {self.output_filename}")
            except IOError as e:
                print(f"[SAVE ERROR] Could not create empty file {self.output_filename}: {e}")
            return # Exit if no points to write

        try:
            with open(self.output_filename, 'w') as f:
                for point_tuple in self.selected_points_set:
                    f.write(f"{point_tuple[0]:.4f} {point_tuple[1]:.4f} {point_tuple[2]:.4f}\n")
            print(f"[SAVE SUCCESS] Saved {len(self.selected_points_set)} unique points from {os.path.basename(self.ply_path)} to {self.output_filename}")
        except IOError as e:
            print(f"[SAVE ERROR] Could not save {self.output_filename}: {e}")

    def reset_selection(self):
        """Clears all selected points for this point cloud."""
        self.selected_indices = []
        self.selected_points_set = set()
        print(f"[RESET] Cleared selection for {os.path.basename(self.ply_path)}")

    def apply_transformation(self, transform_matrix):
        """Applies a 4x4 transformation matrix to the point cloud's positions."""
        homogeneous_positions = np.hstack((self.positions, np.ones((self.n_points, 1))))
        transformed_homogeneous_positions = (transform_matrix @ homogeneous_positions.T).T
        self.positions = transformed_homogeneous_positions[:, :3] / transformed_homogeneous_positions[:, 3:]
        self.is_registered = True
        self.transform_matrix = transform_matrix
        self.update_vbo_data()
        print(f"[TRANSFORM] Applied transformation to {os.path.basename(self.ply_path)}")

    def reset_transformation(self):
        """Resets the point cloud to its original, untransformed positions."""
        self.positions = self.original_positions.copy()
        self.is_registered = False # Important: Mark as not registered
        self.transform_matrix = np.eye(4, dtype=np.float32)
        self.update_vbo_data()
        print(f"[RESET TRANSFORM] Reset transformation for {os.path.basename(self.ply_path)}")

    def save_transformed_ply(self):
        """
        Saves the current (potentially transformed) point cloud positions to a new PLY file,
        preserving original colors if available.
        Only saves if the point cloud is currently marked as 'is_registered'.
        Applies an inverse Y and Z flip to return to the original PLY coordinate system.
        """
        if not self.is_registered:
            print(f"[SAVE TRANSFORMED PLY WARNING] Not saving transformed '{os.path.basename(self.ply_path)}' because its transformation was reset or never applied.")
            return

        print(f"[SAVE TRANSFORMED PLY] Saving transformed point cloud '{os.path.basename(self.ply_path)}' to {self.transformed_ply_output_path}")

        # Get the current (potentially transformed) positions
        # These are in your OpenGL viewer's coordinate system (X, -Y, -Z from original PLY)
        current_viewer_positions = self.positions

        # Apply the inverse flip: negate Y and Z again to get back to original PLY orientation
        # If original was (x,y,z), you loaded (x,-y,-z).
        # To save (x,y,z), you need to transform (x,-y,-z) -> (x,-(-y),-(-z)) = (x,y,z)
        positions_for_saving = current_viewer_positions.copy()
        positions_for_saving[:, 1] *= -1 # Flip Y back
        positions_for_saving[:, 2] *= -1 # Flip Z back


        # Construct vertex data for PLY file
        vertex_data = np.empty(self.n_points, dtype=[
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
        ])

        vertex_data['x'] = positions_for_saving[:, 0]
        vertex_data['y'] = positions_for_saving[:, 1]
        vertex_data['z'] = positions_for_saving[:, 2]
        vertex_data['red'] = self.original_colors_raw[:, 0]
        vertex_data['green'] = self.original_colors_raw[:, 1]
        vertex_data['blue'] = self.original_colors_raw[:, 2]

        el = PlyElement.describe(vertex_data, 'vertex')
        ply_data = PlyData([el], text=False) # Save as binary PLY by default

        try:
            ply_data.write(self.transformed_ply_output_path)
            print(f"[SAVE TRANSFORMED PLY SUCCESS] Transformed point cloud saved for '{os.path.basename(self.ply_path)}'.")
        except IOError as e:
            print(f"[SAVE TRANSFORMED PLY ERROR] Could not save transformed PLY to {self.transformed_ply_output_path}: {e}")

# --- Registration Algorithms ---
def register_rigid_transformation(source_pc, target_pc):
    """
    Registers source_pc to target_pc using their selected points,
    assuming a rigid body transformation (Rotation + Translation).
    Args:
        source_pc (PointCloud): The point cloud to be transformed (moved).
        target_pc (PointCloud): The reference point cloud (fixed).
    Returns:
        np.array: The 4x4 rigid transformation matrix (R | t) if successful, None otherwise.
    """
    source_points = source_pc.positions[source_pc.selected_indices]
    target_points = target_pc.positions[target_pc.selected_indices]

    if len(source_points) < 3 or len(source_points) != len(target_points):
        print(f"[REGISTRATION ERROR] Rigid: Need at least 3 corresponding points, and counts must match: Source has {len(source_points)}, Target has {len(target_points)}.")
        return None

    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)

    demeaned_source = source_points - centroid_source
    demeaned_target = target_points - centroid_target

    H = demeaned_source.T @ demeaned_target

    U, S_diag, Vt = np.linalg.svd(H) # S_diag here is the singular values

    R = Vt.T @ U.T

    # Handle reflection
    if np.linalg.det(R) < 0:
        print("[REGISTRATION WARNING] Rigid: Reflection detected. Adjusting R matrix.")
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = centroid_target - R @ centroid_source

    transform_matrix = np.eye(4, dtype=np.float32)
    transform_matrix[:3, :3] = R
    transform_matrix[:3, 3] = t

    print(f"[REGISTRATION SUCCESS] Rigid: Transformation from {os.path.basename(source_pc.ply_path)} to {os.path.basename(target_pc.ply_path)} computed.")
    print("Transformation Matrix:")
    print(transform_matrix)

    source_pc.apply_transformation(transform_matrix)
    source_pc.reset_selection()
    target_pc.reset_selection()

    return transform_matrix

def register_similarity_transformation(source_pc, target_pc):
    """
    Registers source_pc to target_pc using their selected corresponding points,
    assuming a similarity transformation (Rotation + Translation + Uniform Scale).

    Args:
        source_pc (PointCloud): The point cloud to be transformed (moved).
                                It must have `positions` and `selected_indices` attributes.
        target_pc (PointCloud): The reference point cloud (fixed).
                                It must have `positions` and `selected_indices` attributes.

    Returns:
        np.array: The 4x4 similarity transformation matrix (sR | t) if successful,
                  None otherwise.
    """
    # Extract the selected corresponding points
    # Ensure they are float32 for consistency with typical 3D data
    source_points = source_pc.positions[source_pc.selected_indices].astype(np.float32)
    target_points = target_pc.positions[target_pc.selected_indices].astype(np.float32)

    # --- Input Validation ---
    num_source_points = len(source_points)
    num_target_points = len(target_points)

    if num_source_points < 3:
        print(f"[REGISTRATION ERROR] Similarity: Need at least 3 corresponding points. Source has {num_source_points}.")
        return None
    
    if num_source_points != num_target_points:
        print(f"[REGISTRATION ERROR] Similarity: Counts of corresponding points must match: Source has {num_source_points}, Target has {num_target_points}.")
        return None
    
    # Check for degenerate cases (e.g., all points collinear or coincident)
    # This check is somewhat implicit in the SVD, but an explicit check for
    # non-collinearity for 3 points could be added for robustness if needed.
    # For now, relying on the denominator check for scale and SVD's behavior.

    # --- Step 1: Compute Centroids ---
    # Centering the points simplifies the calculation by separating translation.
    centroid_source = np.mean(source_points, axis=0)
    centroid_target = np.mean(target_points, axis=0)

    # --- Step 2: Demean (Center) the Points ---
    demeaned_source = source_points - centroid_source
    demeaned_target = target_points - centroid_target

    # --- Step 3: Compute the Cross-Covariance Matrix (H) ---
    # H = sum(demeaned_source_i * demeaned_target_i_transpose)
    # This matrix captures the relationship between the two demeaned point sets.
    H = demeaned_source.T @ demeaned_target

    # --- Step 4: Perform Singular Value Decomposition (SVD) on H ---
    U, S_diag, Vt = np.linalg.svd(H)

    # --- Step 5: Compute the Rotation Matrix (R) ---
    # Initial rotation estimate
    R = Vt.T @ U.T

    # --- Step 6: Handle Reflection (if any) ---
    # If the determinant of R is -1, it implies a reflection.
    # We correct this by flipping the sign of the third column of V (or row of Vt).
    if np.linalg.det(R) < 0:
        print("[REGISTRATION WARNING] Similarity: Reflection detected. Adjusting R matrix.")
        Vt[2, :] *= -1  # Flip the sign of the last row of Vt
        R = Vt.T @ U.T # Recompute R with the adjusted Vt

    # --- Step 7: Calculate the Uniform Scale Factor (s) ---
    # The scale factor 's' is derived from the ratio of magnitudes after rotation.
    # s = trace(R_transpose * H) / sum(norm(demeaned_source)^2)
    numerator = np.trace(R.T @ H)
    denominator = np.sum(demeaned_source**2) # Sum of squared norms of demeaned source points

    if denominator == 0:
        print("[REGISTRATION ERROR] Similarity: Demeaned source points have zero variance (all coincident). Cannot calculate scale.")
        return None

    s = numerator / denominator

    # --- Step 8: Calculate the Translation Vector (t) ---
    # The translation adjusts the scaled and rotated source centroid to match the target centroid.
    t = centroid_target - s * R @ centroid_source

    # --- Step 9: Construct the 4x4 Similarity Transformation Matrix ---
    transform_matrix = np.eye(4, dtype=np.float32)
    transform_matrix[:3, :3] = s * R # Apply scale to the rotation component
    transform_matrix[:3, 3] = t      # Set the translation vector

    # --- Success Output ---
    # Using os.path.basename for cleaner file path display, assuming ply_path exists.
    source_name = os.path.basename(source_pc.ply_path) if hasattr(source_pc, 'ply_path') and source_pc.ply_path else "Source PC"
    target_name = os.path.basename(target_pc.ply_path) if hasattr(target_pc, 'ply_path') and target_pc.ply_path else "Target PC"

    print(f"\n[REGISTRATION SUCCESS] Similarity: Transformation from {source_name} to {target_name} computed.")
    print("Transformation Matrix (sR | t):")
    print(transform_matrix)
    print(f"Scale factor (s): {s:.4f}")

    # --- Step 10: Apply the Transformation and Reset Selection ---
    # These actions modify the source_pc in place and clear selections.
    source_pc.apply_transformation(transform_matrix)
    source_pc.reset_selection()
    target_pc.reset_selection() # It's good practice to clear target's selection too.

    return transform_matrix

def register_affine_transformation(source_pc, target_pc):
    """
    Registers source_pc to target_pc using their selected points,
    assuming an affine transformation (Rotation + Translation + Non-uniform Scale + Shear).
    Requires at least 4 corresponding points.
    Args:
        source_pc (PointCloud): The point cloud to be transformed (moved).
        target_pc (PointCloud): The reference point cloud (fixed).
    Returns:
        np.array: The 4x4 affine transformation matrix if successful, None otherwise.
    """
    source_points = source_pc.positions[source_pc.selected_indices]
    target_points = target_pc.positions[target_pc.selected_indices]

    # Affine transformation needs at least 4 non-coplanar points.
    # We'll do a simple check for 4 points.
    if len(source_points) < 4 or len(source_points) != len(target_points):
        print(f"[REGISTRATION ERROR] Affine: Need at least 4 corresponding points, and counts must match: Source has {len(source_points)}, Target has {len(target_points)}.")
        return None

    # Construct the A and B matrices for Ax=B, where x is the transformation
    # P_target = M * P_source (in homogeneous coordinates)
    # P_target_i_hom = M * P_source_i_hom
    # This can be solved as B = A * X, where X is the 3x4 transformation matrix (M[:3,:])
    # A consists of the source points (x, y, z, 1) and B consists of the target points (x, y, z)

    # Convert to homogeneous coordinates for the source points
    A = np.hstack((source_points, np.ones((len(source_points), 1)))) # N x 4 matrix

    # The target points are the 'B' side, but reshape for the least squares solver
    B = target_points # N x 3 matrix

    # Solve for the 3x4 transformation matrix (excluding the last row of the 4x4 matrix)
    # M_affine_top_3_rows = np.linalg.lstsq(A, B, rcond=None)[0].T
    # This might give incorrect results if A is not invertible or ill-conditioned.
    # A more robust way to solve for affine transformation (P_target = M * P_source)
    # is to augment the source points with ones and solve for each target coordinate separately.

    # Let's consider a slightly different setup for least squares:
    # We want to find a 3x4 matrix M_top such that M_top @ P_source_homogeneous_T = P_target_T
    # This means M_top = P_target_T @ P_source_homogeneous_T_pseudoinverse

    # Augment source points with a 1 for the affine component
    A_hom = np.hstack((source_points, np.ones((len(source_points), 1)))).T # 4 x N

    # Target points directly
    B_target = target_points.T # 3 x N

    # Solve the linear system (M_top @ A_hom = B_target) for M_top
    # M_top (3x4) = B_target (3xN) @ A_hom_pseudo_inverse (N x 4)
    # Using np.linalg.lstsq: it solves ax = b for x
    # Here, x is M_top.T (4x3), a is A_hom.T (N x 4), b is B_target.T (N x 3)
    try:
        M_top_T, residuals, rank, s = np.linalg.lstsq(A_hom.T, B_target.T, rcond=None)
        M_top = M_top_T.T # This is our 3x4 affine transformation matrix
    except np.linalg.LinAlgError as e:
        print(f"[REGISTRATION ERROR] Affine: Linear algebra error during solve: {e}")
        return None

    transform_matrix = np.eye(4, dtype=np.float32)
    transform_matrix[:3, :] = M_top # Assign the computed 3x4 matrix

    print(f"[REGISTRATION SUCCESS] Affine: Transformation from {os.path.basename(source_pc.ply_path)} to {os.path.basename(target_pc.ply_path)} computed.")
    print("Transformation Matrix:")
    print(transform_matrix)

    source_pc.apply_transformation(transform_matrix)
    source_pc.reset_selection()
    target_pc.reset_selection()

    return transform_matrix
    
# Assuming open3d is imported as o3d at the top of your script: import open3d as o3d
# Assuming numpy is imported as np: import numpy as np

def register_open3d_similarity_transformation(source_pc, target_pc):
    """
    Performs similarity transformation using Open3D's TransformationEstimationPointToPoint
    with scaling based on manually picked corresponding points.
    """
    source_points = source_pc.positions[source_pc.selected_indices].astype(np.float32)
    target_points = target_pc.positions[target_pc.selected_indices].astype(np.float32)

    if len(source_points) < 3 or len(target_points) < 3:
        print("\n[Open3D REGISTRATION ERROR] Need at least 3 points picked on both source and target for Open3D Similarity.")
        return None
    elif len(source_points) != len(target_points):
        print(f"\n[Open3D REGISTRATION ERROR] Number of picked points must match ({len(source_points)} source vs {len(target_points)} target).")
        return None

    print(f"\n[Open3D REGISTRATION] Proceeding with {len(source_points)} point pairs for Open3D Similarity.")

    # Convert picked points to Open3D PointCloud objects for transformation estimation
    source_picked_pcd = o3d.geometry.PointCloud()
    source_picked_pcd.points = o3d.utility.Vector3dVector(source_points)

    target_picked_pcd = o3d.geometry.PointCloud()
    target_picked_pcd.points = o3d.utility.Vector3dVector(target_points)

    # Create correspondence set (one-to-one mapping by index)
    num_points = len(source_points)
    corres = o3d.utility.Vector2iVector(np.array([[i, i] for i in range(num_points)]))

    # Compute Similarity Transformation (Rigid + Scaling) using Open3D
    print("[Open3D REGISTRATION] Computing transformation (with scaling)...")
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    trans_similarity_o3d = estimation.compute_transformation(source_picked_pcd, target_picked_pcd, corres)

    if trans_similarity_o3d is not None and not np.allclose(trans_similarity_o3d, np.identity(4)):
        print("[Open3d REGISTRATION] Computed Transformation Matrix:")
        print(trans_similarity_o3d)
        source_pc.apply_transformation(trans_similarity_o3d)
        source_pc.is_registered = True
        return trans_similarity_o3d
    else:
        print("[Open3D REGISTRATION WARNING] Open3D did not compute a meaningful transformation.")
        return None

# --- Main application -------------------------------------------------------
def main(ply_paths_list=None):
    """Main function to initialize, run, and clean up the point cloud viewer."""
    ply_paths = []

    if ply_paths_list is not None:
        ply_paths = ply_paths_list
        print(f"Loading point clouds from provided list: {ply_paths}")
    elif len(sys.argv) > 1:
        ply_paths = sys.argv[1:]
        print(f"Loading point clouds from command-line arguments: {ply_paths}")
    else:
        print("\nNo point cloud files provided. You can either:")
        print("  1. Run the script with paths: python your_script.py pc1.ply pc2.ply")
        print("  2. Call the main function with a list of paths from another script.")
        print("  3. Or, provide a directory path now to scan for .ply files.")

        input_dir = input("\nPlease enter the directory path to scan for .ply files: ").strip()

        if not os.path.isdir(input_dir):
            print(f"Error: Directory '{input_dir}' not found. Exiting.")
            sys.exit(1)

        for ext in ['*.ply', '*.PLY']:
            ply_paths.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))

        if not ply_paths:
            print(f"No .ply files found in directory: {input_dir}. Exiting.")
            sys.exit(1)

        print(f"Found {len(ply_paths)} .ply files in '{input_dir}':")
        for p in ply_paths:
            print(f"- {p}")

    if len(ply_paths) < 2:
        print("Error: At least two point cloud files are required for this viewer.")
        print(f"Found only {len(ply_paths)}: {ply_paths}. Exiting.")
        sys.exit(1)

    # GLFW + OpenGL initialization
    if not glfw.init():
        print("Failed to init GLFW"); sys.exit(1)

    glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)
    glfw.window_hint(glfw.CLIENT_API, glfw.OPENGL_API)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

    monitor = glfw.get_primary_monitor()
    if not monitor:
        print("Failed to get primary monitor"); glfw.terminate(); sys.exit(1)
    video_mode = glfw.get_video_mode(monitor)
    if not video_mode:
        print("Failed to get video mode"); glfw.terminate(); sys.exit(1)

    # Make a window that comfortably fits on laptop screens (e.g., 80% of desktop, capped)
    desktop_w, desktop_h = video_mode.size.width, video_mode.size.height
    window_width  = int(min(0.8 * desktop_w, 1600))
    window_height = int(min(0.8 * desktop_h, 1000))

    glfw.window_hint(glfw.DECORATED, glfw.TRUE)
    glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
    window = glfw.create_window(window_width, window_height, "MUSTAR: MUlti-stage Surgical Transformation And Registration", None, None)
    if not window:
        print("Failed to create window"); glfw.terminate(); sys.exit(1)
        
    # Center the window on the primary monitor
    mx, my = glfw.get_monitor_pos(monitor) or (0, 0)
    glfw.set_window_pos(
        window,
        mx + (desktop_w - window_width)//2,
        my + (desktop_h - window_height)//2
    )

    
    glfw.make_context_current(window)

    glEnable(GL_PROGRAM_POINT_SIZE)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND) # Enable blending for transparency
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA) # Standard alpha blending

    point_size_range = glGetFloatv(GL_POINT_SIZE_RANGE)
    print(f"\n[OpenGL Info] GL_POINT_SIZE_RANGE: Min={point_size_range[0]}, Max={point_size_range[1]}")
    point_size_granularity = glGetFloatv(GL_POINT_SIZE_GRANULARITY)
    print(f"[OpenGL Info] GL_POINT_SIZE_GRANULARITY: {point_size_granularity}")

    # Load separate shader files
    # Make sure these paths are correct for your system!
    # IMPORTANT: Update these paths if your shaders are not in this exact location!
    # For common systems, these might be relative paths or absolute paths.
    # A safer approach for distribution is to bundle shaders with the script.
    # For now, I'm assuming you have them at these specified paths.
    # You might need to change these to reflect your actual shader locations.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    shader_dir = "./resources/programs/" # os.path.join(script_dir, "resources", "programs") # Adjust this path if shaders are elsewhere

    try:
        vert = load_shader(os.path.join(shader_dir, "pointmarker_vertex.glsl"), "VERTEX_SHADER")
        frag = load_shader(os.path.join(shader_dir, "pointmarker_fragment.glsl"), "FRAGMENT_SHADER")
    except RuntimeError as e:
        print(f"Error loading shaders: {e}")
        print(f"Please ensure 'pointmarker_vertex.glsl' and 'pointmarker_fragment.glsl' are in '{shader_dir}'")
        glfw.terminate()
        sys.exit(1)


    program = glCreateProgram()
    glAttachShader(program, vert)
    glAttachShader(program, frag)
    glLinkProgram(program)
    if glGetProgramiv(program, GL_LINK_STATUS) != GL_TRUE:
        print(glGetProgramInfoLog(program).decode()); sys.exit(1)

    loc_v = glGetAttribLocation(program, "in_vert")
    loc_c = glGetAttribLocation(program, "in_color")
    loc_alpha = glGetUniformLocation(program, "u_alpha")

    point_clouds = []
    for path in ply_paths:
        point_clouds.append(PointCloud(path, program, loc_v, loc_c, loc_alpha))

    current_pc_index = 0
    current_point_cloud = point_clouds[current_pc_index]

    vao_mark = glGenVertexArrays(1); glBindVertexArray(vao_mark)
    vbo_mark = glGenBuffers(1); glBindBuffer(GL_ARRAY_BUFFER, vbo_mark)
    glBufferData(GL_ARRAY_BUFFER, 0, None, GL_DYNAMIC_DRAW)
    glEnableVertexAttribArray(loc_v)
    glEnableVertexAttribArray(loc_c)
    stride = 6 * ctypes.sizeof(ctypes.c_float)
    glVertexAttribPointer(loc_v, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
    # FIXED: Use ctypes.sizeof() for the offset
    glVertexAttribPointer(loc_c, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * ctypes.sizeof(ctypes.c_float)))
    glBindVertexArray(0)

    # UPDATED: Camera and Scene parameters
    # These will now be managed by the recenter_and_zoom_to_pc function
    model = np.eye(4, dtype=np.float32)
    initial_eye = np.array([0, 0, 5], dtype=np.float32)
    target = np.array([0, 0, 0], dtype=np.float32)
    up = np.array([0, 1, 0], dtype=np.float32)
    initial_distance = np.linalg.norm(initial_eye - target)

    yaw, pitch = 0.0, 0.0
    current_eye = initial_eye.copy()

    # Initial camera setup
    f = (target - current_eye); f /= np.linalg.norm(f)
    s_vec = np.cross(f, up); s_vec /= np.linalg.norm(s_vec)
    u_vec = np.cross(s_vec, f)
    M_cam = np.eye(4, dtype=np.float32)
    M_cam[0, :3], M_cam[1, :3], M_cam[2, :3] = s_vec, u_vec, -f
    T_cam = np.eye(4, dtype=np.float32); T_cam[:3, 3] = -current_eye
    view = M_cam @ T_cam

    w, h = glfw.get_framebuffer_size(window)
    aspect = w / float(h)
    fovy = np.radians(45.0)
    f_proj = 1.0 / np.tan(fovy / 2)
    near, far = 0.1, 100.0
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f_proj / aspect
    proj[1, 1] = f_proj
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2 * far * near) / (near - far)
    proj[3, 2] = -1

    glUseProgram(program)
    glUniformMatrix4fv(glGetUniformLocation(program, "m_model"), 1, GL_TRUE, model)
    # Corrected line: glUniformMatrix4fv instead of glUniformMatrix44fv
    glUniformMatrix4fv(glGetUniformLocation(program, "m_proj"),  1, GL_TRUE, proj)
    glUniformMatrix4fv(glGetUniformLocation(program, "m_camera"),1, GL_TRUE, view)
    glUniform1f(loc_alpha, 1.0)

    imgui.create_context()
    impl = GlfwRenderer(window)

    last_selected_coords = None

    dragging = False
    last_x, last_y = 0.0, 0.0

    selected_for_registration_indices = [False] * len(point_clouds)

    # New state variables for source/target selection for registration
    source_pc_reg_idx = -1
    target_pc_reg_idx = -1

    visualize_registration_mode = False
    initial_visualize_mode = False
    registered_source_pc = None
    registered_target_pc = None

    initial_vis_pc1 = None
    initial_vis_pc2 = None

    # New: Registration method selection
    registration_methods = ["Rigid (Rotation & Translation)", "Similarity (Rotation, Translation & Scale)", "Affine", "Open3D Similarity (PointToPoint)"]
    selected_registration_method_idx = 0 # Default to Rigid

    # NEW FUNCTION: Camera auto-framing
    def recenter_and_zoom_to_pc(pc):
        nonlocal initial_eye, target, initial_distance, yaw, pitch
        if pc.positions.size == 0:
            print("[RECENTER] Point cloud is empty, cannot recenter.")
            return

        min_bounds = np.min(pc.positions, axis=0)
        max_bounds = np.max(pc.positions, axis=0)
        
        # Calculate the centroid and the longest diagonal of the bounding box
        new_target = (min_bounds + max_bounds) / 2.0
        diagonal_length = np.linalg.norm(max_bounds - min_bounds)

        # Set the target (look-at point) to the centroid
        target[:] = new_target

        # Adjust the initial distance based on the bounding box size
        # A good rule of thumb is 1.5-2.0 times the diagonal length
        new_initial_distance = diagonal_length * 2.0
        
        # Set the camera position and distance
        initial_eye = new_target + np.array([0, 0, new_initial_distance], dtype=np.float32)
        initial_distance = new_initial_distance
        
        # Reset camera orbit angles for a consistent view
        yaw, pitch = 0.0, 0.0
        
        # Dynamically adjust point size. A reasonable size is a fraction of the bounding box diagonal.
        pc.point_size = max(0.001, diagonal_length * 0.005)
        print(f"[RECENTER] Recalculated camera position, target, and point size for '{os.path.basename(pc.ply_path)}'.")

    # Initial call to frame the first point cloud
    recenter_and_zoom_to_pc(current_point_cloud)

    def mouse_button_callback(win, button, action, mods):
        nonlocal dragging, last_x, last_y, current_eye, view, yaw, pitch, last_selected_coords, current_point_cloud, visualize_registration_mode, initial_visualize_mode

        if imgui.get_io().want_capture_mouse:
            return

        if button == glfw.MOUSE_BUTTON_LEFT:
            shift_down = (mods & glfw.MOD_SHIFT) != 0
            if action == glfw.PRESS and shift_down:
                dragging = True
                last_x, last_y = glfw.get_cursor_pos(win)
            elif action == glfw.RELEASE and dragging:
                dragging = False
            elif action == glfw.PRESS and not shift_down and not visualize_registration_mode and not initial_visualize_mode:
                x, y = glfw.get_cursor_pos(win)
                win_w, win_h = glfw.get_window_size(win)
                fb_w, fb_h = glfw.get_framebuffer_size(win)
                
                # Convert cursor coords (window space) -> framebuffer space
                scale_x = fb_w / max(1, win_w)
                scale_y = fb_h / max(1, win_h)
                fx = x * scale_x
                fy = y * scale_y

                idx = pick_point(fx, fy, fb_w, fb_h, view, proj, current_point_cloud.positions)

                if idx is not None:
                    point_coords = current_point_cloud.positions[idx]
                    point_tuple = tuple(point_coords)

                    if point_tuple not in current_point_cloud.selected_points_set:
                        current_point_cloud.selected_indices.append(idx)
                        current_point_cloud.selected_points_set.add(point_tuple)

                    last_selected_coords = point_coords

                    glBindVertexArray(vao_mark)
                    current_point_cloud.update_marker_vbo(vbo_mark)
                    glBindVertexArray(0)


    def cursor_pos_callback(win, xpos, ypos):
        nonlocal last_x, last_y, yaw, pitch
        if imgui.get_io().want_capture_mouse:
            return

        if dragging:
            dx = xpos - last_x
            dy = ypos - last_y
            last_x, last_y = xpos, ypos

            sensitivity = 0.005
            yaw    += dx * sensitivity
            pitch  += dy * sensitivity
            pitch = np.clip(pitch, -np.pi/2 + 0.1, np.pi/2 - 0.1)

    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_pos_callback)
    glfw.set_key_callback(window, key_callback)

    marker_point_size = 10.0

    glBindVertexArray(vao_mark)
    current_point_cloud.update_marker_vbo(vbo_mark)
    glBindVertexArray(0)

    # --- Render loop ---
    while not glfw.window_should_close(window):
        glfw.poll_events()
        impl.process_inputs()

        imgui.new_frame()
        imgui.begin("Registration Info")

        # --- Point Cloud Selection Buttons ---
        imgui.text("Current Point Cloud Display:")
        if visualize_registration_mode:
            imgui.text_colored("Active: Post-Registration Visualization", 1.0, 1.0, 0.0, 1.0) # Yellow text
            imgui.separator()
            imgui.text("Transparency (Post-Registration Visualization):")

            # Slider for registered_source_pc
            if registered_source_pc:
                alpha_src_ref = [registered_source_pc.alpha]
                changed_alpha_src, alpha_src_ref[0] = imgui.slider_float(
                    f"Alpha: {os.path.basename(registered_source_pc.ply_path)}",
                    alpha_src_ref[0], 0.0, 1.0, "%.2f"
                )
                if changed_alpha_src:
                    registered_source_pc.alpha = alpha_src_ref[0]

            # Slider for registered_target_pc
            if registered_target_pc:
                alpha_tgt_ref = [registered_target_pc.alpha]
                changed_alpha_tgt, alpha_tgt_ref[0] = imgui.slider_float(
                    f"Alpha: {os.path.basename(registered_target_pc.ply_path)}",
                    alpha_tgt_ref[0], 0.0, 1.0, "%.2f"
                )
                if changed_alpha_tgt:
                    registered_target_pc.alpha = alpha_tgt_ref[0]

            imgui.separator()
        elif initial_visualize_mode:
            imgui.text_colored("Active: Initial Alignment Visualization", 0.0, 1.0, 1.0, 1.0) # Cyan text
            imgui.separator()
            imgui.text("Transparency (Initial Visualization):")

            # Slider for initial_vis_pc1
            alpha_pc1_ref = [initial_vis_pc1.alpha]
            changed_alpha_pc1, alpha_pc1_ref[0] = imgui.slider_float(
                f"Alpha: {os.path.basename(initial_vis_pc1.ply_path)}",
                alpha_pc1_ref[0], 0.0, 1.0, "%.2f"
            )
            if changed_alpha_pc1:
                initial_vis_pc1.alpha = alpha_pc1_ref[0]

            # Slider for initial_vis_pc2
            alpha_pc2_ref = [initial_vis_pc2.alpha]
            changed_alpha_pc2, alpha_pc2_ref[0] = imgui.slider_float(
                f"Alpha: {os.path.basename(initial_vis_pc2.ply_path)}",
                alpha_pc2_ref[0], 0.0, 1.0, "%.2f"
            )
            if changed_alpha_pc2:
                initial_vis_pc2.alpha = alpha_pc2_ref[0]

            imgui.separator()
        else: # Normal mode UI elements
            imgui.text(f"Active: {os.path.basename(current_point_cloud.ply_path)}")

        # Common exit button for any visualization mode
        if visualize_registration_mode or initial_visualize_mode:
            imgui.separator()
            if imgui.button("Exit Visualization Mode"):
                visualize_registration_mode = False
                initial_visualize_mode = False
                # Reset alpha values when exiting visualization mode
                if initial_vis_pc1: initial_vis_pc1.alpha = 1.0
                if initial_vis_pc2: initial_vis_pc2.alpha = 1.0
                if registered_source_pc: registered_source_pc.alpha = 1.0
                if registered_target_pc: registered_target_pc.alpha = 1.0

                # Revert to showing the first PC or current_point_cloud before visualization
                current_point_cloud = point_clouds[0] # or whatever makes sense as default
                # Call the new function to re-frame the camera
                recenter_and_zoom_to_pc(current_point_cloud)

                glBindVertexArray(vao_mark)
                current_point_cloud.update_marker_vbo(vbo_mark)
                glBindVertexArray(0)
        else: # Normal mode UI elements
            imgui.text(f"Total Points: {current_point_cloud.n_points}")
            imgui.text(f"Selected Points: {len(current_point_cloud.selected_points_set)}")

            if last_selected_coords is not None:
                imgui.text(f"Last Selected Point: X:{last_selected_coords[0]:.4f} Y:{last_selected_coords[1]:.4f} Z:{last_selected_coords[2]:.4f}")
            else:
                imgui.text("Last Selected Point: None")

            current_zoom_level_ref = [current_point_cloud.zoom_level]
            changed_zoom, current_zoom_level_ref[0] = imgui.slider_float("Zoom Level", current_zoom_level_ref[0], -1.0, 1.0)
            if changed_zoom:
                current_point_cloud.zoom_level = current_zoom_level_ref[0]

            current_point_size_ref = [current_point_cloud.point_size]
            changed_point_size, current_point_size_ref[0] = imgui.slider_float("Point Size", current_point_size_ref[0], 0.001, 20.0)
            if changed_point_size:
                current_point_cloud.point_size = current_point_size_ref[0]

            imgui.separator()
            
            # --- Reset Selection Button for Current Point Cloud ---
            if imgui.button(f"Reset Selected Points for {os.path.basename(current_point_cloud.ply_path)}"):
                current_point_cloud.reset_selection()
                last_selected_coords = None
                glBindVertexArray(vao_mark)
                current_point_cloud.update_marker_vbo(vbo_mark)
                glBindVertexArray(0)

            # --- Reset Transformation for EACH Point Cloud ---
            imgui.text("Reset Transformation for a Point Cloud:")
            for i, pc in enumerate(point_clouds):
                if imgui.button(f"Reset Transformation for {os.path.basename(pc.ply_path)}"):
                    pc.reset_transformation()
                    # If the PC being reset is the one currently displayed, re-center the view.
                    if pc is current_point_cloud:
                        recenter_and_zoom_to_pc(current_point_cloud)
                    
                    # Ensure markers are updated if positions changed
                    glBindVertexArray(vao_mark)
                    current_point_cloud.update_marker_vbo(vbo_mark)
                    glBindVertexArray(0)
                    
                    # If the current PC was one of the registered ones, clear the visualization state
                    if pc is registered_source_pc or pc is registered_target_pc:
                        visualize_registration_mode = False
                        registered_source_pc = None
                        registered_target_pc = None
                    initial_visualize_mode = False # Also exit initial vis if a transform is reset
                    
            imgui.separator()

            imgui.text("Switch Active Point Cloud:")
            for i, pc in enumerate(point_clouds):
                if imgui.button(f"Load PC {i+1} ({os.path.basename(pc.ply_path)})"):
                    current_pc_index = i
                    current_point_cloud = point_clouds[current_pc_index]
                    last_selected_coords = None
                    
                    # Call the new function to re-frame the camera
                    recenter_and_zoom_to_pc(current_point_cloud)

                    glBindVertexArray(vao_mark)
                    current_point_cloud.update_marker_vbo(vbo_mark)
                    glBindVertexArray(0)
            imgui.separator()

            # --- Registration Section ---
            imgui.text("Select Two Clouds for Registration:")
            num_checked = 0
            pc_to_register_candidates = [] # Store (index, PointCloud object) of checked ones

            for i, pc in enumerate(point_clouds):
                label = f"PC {i+1}: {os.path.basename(pc.ply_path)}"
                if pc.is_registered:
                    label += " (Registered)"

                # ImGui.checkbox returns (changed, new_value)
                changed, selected_for_registration_indices[i] = imgui.checkbox(label, selected_for_registration_indices[i])
                if changed: # If a checkbox state changed, reset the source/target selection
                    source_pc_reg_idx = -1
                    target_pc_reg_idx = -1

                if selected_for_registration_indices[i]:
                    num_checked += 1
                    pc_to_register_candidates.append((i, pc))

            imgui.separator() # Add a separator for better visual grouping

            # Determine if the 'Register' button should be "logically" enabled
            register_button_enabled = (num_checked == 2)

            # Handle radio button logic only if exactly two point clouds are checked
            if register_button_enabled:
                # If no source/target has been explicitly selected yet, default to the first as source, second as target
                if source_pc_reg_idx == -1 and target_pc_reg_idx == -1:
                    source_pc_reg_idx = pc_to_register_candidates[0][0] # Index of the first checked PC
                    target_pc_reg_idx = pc_to_register_candidates[1][0] # Index of the second checked PC

                imgui.text("Choose Fixed (Target) Point Cloud:")
                # Radio buttons for selecting Source/Target
                # pc_to_register_candidates contains (index, pc_object) tuples for the two selected PCs
                for i, (pc_idx, pc_obj) in enumerate(pc_to_register_candidates):
                    is_target_radio_current = (pc_idx == target_pc_reg_idx)
                    
                    if imgui.radio_button(f"Fixed: {os.path.basename(pc_obj.ply_path)}", is_target_radio_current):
                        # If this radio button was just selected, it means this PC is the target
                        target_pc_reg_idx = pc_idx
                        # The other PC must then be the source
                        other_pc_idx = pc_to_register_candidates[1-i][0]
                        source_pc_reg_idx = other_pc_idx
                        print(f"Registration selection: Source={os.path.basename(point_clouds[source_pc_reg_idx].ply_path)}, Target={os.path.basename(point_clouds[target_pc_reg_idx].ply_path)}")

                imgui.separator()
            else:
                # If not exactly two PCs are checked, disable radio buttons and reset selection
                source_pc_reg_idx = -1
                target_pc_reg_idx = -1
                imgui.text_disabled("Select exactly two point clouds to choose source/target.")
                # No need to push/pop styles here, as the radio buttons are not displayed.

            # NEW: Dropdown for Registration Method
            imgui.text("Registration Method:")
            # Use imgui.core.combo directly
            clicked_combo, selected_registration_method_idx = imgui.combo(
                "##RegistrationMethod", # Label, use "##" for hidden label if text is above
                selected_registration_method_idx,
                registration_methods
            )
            imgui.separator()

            # Now, the 'Register' button itself
            if not register_button_enabled:
                imgui.text_disabled("Select exactly two point clouds to enable 'Register' button.")
                # Manually "disable" the button by pushing style colors
                imgui.push_style_color(imgui.COLOR_BUTTON, 0.2, 0.2, 0.2, 1.0) # Gray
                imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED, 0.2, 0.2, 0.2, 1.0)
                imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 0.2, 0.2, 0.2, 1.0)

            # The button call itself doesn't change, but its action is conditional
            if imgui.button("Register Selected Clouds"):
                if register_button_enabled: # Only execute if logically enabled (2 PCs checked)
                    if source_pc_reg_idx != -1 and target_pc_reg_idx != -1 and source_pc_reg_idx != target_pc_reg_idx:
                        source_pc_reg = point_clouds[source_pc_reg_idx]
                        target_pc_reg = point_clouds[target_pc_reg_idx]

                        print(f"\n[REGISTRATION] Attempting to register '{os.path.basename(source_pc_reg.ply_path)}' (Source) to '{os.path.basename(target_pc_reg.ply_path)}' (Target)...")

                        if len(source_pc_reg.selected_points_set) < 3 or len(source_pc_reg.selected_points_set) != len(target_pc_reg.selected_points_set):
                            print("[REGISTRATION ERROR] Both selected clouds must have at least 3 points, and the number of selected points must match for registration.")
                        else:
                            transform = None
                            if selected_registration_method_idx == 0: # Rigid
                                print("[REGISTRATION TYPE] Performing Rigid Transformation.")
                                transform = register_rigid_transformation(source_pc_reg, target_pc_reg)
                            elif selected_registration_method_idx == 1: # Similarity
                                print("[REGISTRATION TYPE] Performing Similarity Transformation.")
                                transform = register_similarity_transformation(source_pc_reg, target_pc_reg)
                            elif selected_registration_method_idx == 2: # AFFINE (Index 2 in the list)
                                print("[REGISTRATION TYPE] Performing Affine Transformation.")
                                transform = register_affine_transformation(source_pc_reg, target_pc_reg)
                            elif selected_registration_method_idx == 3: # <--- ADD THIS BLOCK (Index 3 in the list)
                                print("[REGISTRATION TYPE] Performing Open3D Similarity (PointToPoint) Transformation.")
                                transform = register_open3d_similarity_transformation(source_pc_reg, target_pc_reg)
                            else:
                                print("[REGISTRATION ERROR] Unknown registration method selected.")

                            if transform is not None:
                                print("[REGISTRATION] Registration complete. Clearing selection flags and setting visualization mode.")
                                # Reset checkbox states after successful registration
                                for idx in [source_pc_reg_idx, target_pc_reg_idx]:
                                    selected_for_registration_indices[idx] = False
                                source_pc_reg_idx = -1
                                target_pc_reg_idx = -1

                                # Set the state for post-registration visualization
                                visualize_registration_mode = True
                                initial_visualize_mode = False # Exit initial mode if active
                                registered_source_pc = source_pc_reg
                                registered_target_pc = target_pc_reg
                                current_point_cloud = registered_source_pc # Set current to source for initial camera
                                
                                # Call the new function to re-frame the camera
                                recenter_and_zoom_to_pc(registered_source_pc)

                                # Update marker VBO (markers are cleared by register_point_clouds)
                                glBindVertexArray(vao_mark)
                                current_point_cloud.update_marker_vbo(vbo_mark) # This will be empty now
                                glBindVertexArray(0)

                            else:
                                print("[REGISTRATION] Registration failed.")
                    else:
                        print("[REGISTRATION WARNING] Invalid source/target selection for registration. Ensure two distinct PCs are chosen via radio buttons.")
                else:
                    print("[REGISTRATION WARNING] Button clicked but not logically enabled. Select exactly two point clouds.")

            # Pop the style colors if they were pushed
            if not register_button_enabled:
                imgui.pop_style_color(3) # Pop 3 colors that were pushed

            imgui.separator() # Separator between Register and visualization buttons

            # --- Initial Visualization Button ---
            # This button is active if exactly two point clouds are checked AND we are not already in any visualization mode.
            initial_visualize_button_enabled = (num_checked == 2 and not visualize_registration_mode and not initial_visualize_mode)

            if not initial_visualize_button_enabled:
                imgui.text_disabled("Select exactly two point clouds to enable 'Initial Visualization'.")
                imgui.push_style_color(imgui.COLOR_BUTTON, 0.2, 0.2, 0.2, 1.0)
                imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED, 0.2, 0.2, 0.2, 1.0)
                imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 0.2, 0.2, 0.2, 1.0)

            if imgui.button("Initial Visualization"):
                if initial_visualize_button_enabled:
                    initial_visualize_mode = True
                    visualize_registration_mode = False # Ensure not in post-reg mode
                    # Store which PCs are being initially visualized
                    initial_vis_pc1 = pc_to_register_candidates[0][1] # Get PointCloud object from (index, PC) tuple
                    initial_vis_pc2 = pc_to_register_candidates[1][1]
                    # Set the current point cloud to the first one for camera controls
                    current_point_cloud = initial_vis_pc1
                    
                    # Call the new function to re-frame the camera
                    recenter_and_zoom_to_pc(current_point_cloud)

                    glBindVertexArray(vao_mark) # Update markers for the active PC
                    current_point_cloud.update_marker_vbo(vbo_mark)
                    glBindVertexArray(0)
                    print("[INITIAL VISUALIZATION] Entering initial alignment visualization mode.")
                else:
                    print("[INITIAL VISUALIZATION WARNING] Button clicked but not enabled.")

            if not initial_visualize_button_enabled:
                imgui.pop_style_color(3)

            # --- Post-Registration Visualization Button ---
            # This button is only active if a registration has successfully occurred and we are not already in visualization mode
            visualize_button_enabled = (registered_source_pc is not None and registered_target_pc is not None and not visualize_registration_mode and not initial_visualize_mode)

            if not visualize_button_enabled:
                imgui.text_disabled("Perform a registration to enable 'Visualize Registration'.")
                imgui.push_style_color(imgui.COLOR_BUTTON, 0.2, 0.2, 0.2, 1.0)
                imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED, 0.2, 0.2, 0.2, 1.0)
                imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 0.2, 0.2, 0.2, 1.0)

            if imgui.button("Visualize Registration"):
                if visualize_button_enabled:
                    visualize_registration_mode = True
                    initial_visualize_mode = False
                    # Set the current point cloud to the source, so its zoom/point_size controls apply
                    current_point_cloud = registered_source_pc
                    
                    # Call the new function to re-frame the camera
                    recenter_and_zoom_to_pc(current_point_cloud)

                    glBindVertexArray(vao_mark)
                    current_point_cloud.update_marker_vbo(vbo_mark)
                    glBindVertexArray(0)
                    print("[VISUALIZE] Entering registration visualization mode.")
                else:
                    print("[VISUALIZE WARNING] 'Visualize Registration' button clicked but not enabled.")

            if not visualize_button_enabled:
                imgui.pop_style_color(3)


        imgui.separator()

        # --- Update camera from orbit parameters + zoom ---
        s = current_point_cloud.zoom_level
        if s >= 0:
            dist_scale = 1.0 / (1.0 + 2.0 * s)
        else:
            dist_scale = 1.0 - 2.0 * s
        radius = initial_distance * dist_scale

        x = radius * np.cos(pitch) * np.sin(yaw)
        y = radius * np.sin(pitch)
        z = radius * np.cos(pitch) * np.cos(yaw)
        current_eye = target + np.array([x, y, z], dtype=np.float32)

        f = (target - current_eye); f /= np.linalg.norm(f)
        s_vec = np.cross(f, up);       s_vec /= np.linalg.norm(s_vec)
        u_vec = np.cross(s_vec, f)
        M_cam = np.eye(4, dtype=np.float32)
        M_cam[0, :3], M_cam[1, :3], M_cam[2, :3] = s_vec, u_vec, -f
        T_cam = np.eye(4, dtype=np.float32); T_cam[:3, 3] = -current_eye
        view = M_cam @ T_cam

        glUseProgram(program)
        glUniformMatrix4fv(glGetUniformLocation(program, "m_camera"), 1, GL_TRUE, view)

        current_distance = np.linalg.norm(target - current_eye)
        imgui.text(f"Current Distance: {current_distance:.2f}")
        imgui.text(f"Distance Scale:    {dist_scale:.2f}")
        
        imgui.separator()
        if imgui.button("Close and Continue"):
            # Close this initial window so main.py can proceed
            glfw.set_window_should_close(window, True)
        
        imgui.end()

        current_width, current_height = glfw.get_framebuffer_size(window)
        glViewport(0, 0, current_width, current_height)
        aspect = current_width / float(current_height)
        proj[0, 0] = f_proj / aspect
        glUseProgram(program)
        glUniformMatrix4fv(glGetUniformLocation(program, "m_proj"), 1, GL_TRUE, proj)

        glClearColor(0.1, 0.1, 0.1, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glUseProgram(program)

        # --- Drawing Logic based on Visualization Mode ---
        objects_to_draw = []
        if visualize_registration_mode and registered_source_pc and registered_target_pc:
            objects_to_draw.append(registered_source_pc)
            objects_to_draw.append(registered_target_pc)
        elif initial_visualize_mode and initial_vis_pc1 and initial_vis_pc2:
            objects_to_draw.append(initial_vis_pc1)
            objects_to_draw.append(initial_vis_pc2)
        else: # Normal mode
            objects_to_draw.append(current_point_cloud)

        opaque_objects = []
        transparent_objects = []
        for pc in objects_to_draw:
            if pc.alpha >= 0.99:
                opaque_objects.append(pc)
            else:
                transparent_objects.append(pc)

        # Sort transparent objects from farthest to nearest
        def distance_to_camera(pc):
            centroid = np.mean(pc.positions, axis=0)
            return np.linalg.norm(centroid - current_eye)

        transparent_objects.sort(key=distance_to_camera, reverse=True) # Farthest first

        # Draw Opaque Objects
        for pc in opaque_objects:
            pc.draw(pc.point_size)

        # Draw Transparent Objects
        for pc in transparent_objects:
            pc.draw(pc.point_size)

        # Draw Markers (always opaque and on top)
        pc_with_markers = None
        if visualize_registration_mode and registered_source_pc:
            # When visualizing registered clouds, markers for the transformed source PC are relevant
            pc_with_markers = registered_source_pc
        elif initial_visualize_mode and initial_vis_pc1:
            # When visualizing initial clouds, markers for the first selected PC are relevant
            pc_with_markers = initial_vis_pc1
        else:
            # In normal mode, markers for the currently active PC are relevant
            pc_with_markers = current_point_cloud

        if pc_with_markers and pc_with_markers.selected_indices:
            glUseProgram(program)
            glUniform1f(loc_alpha, 1.0) # Markers are always fully opaque
            glDepthMask(GL_TRUE) # Markers always write depth
            glBindVertexArray(vao_mark)
            pc_with_markers.update_marker_vbo(vbo_mark) # Update VBO for the specific PC's markers
            glPointSize(marker_point_size)
            glDrawArrays(GL_POINTS, 0, len(pc_with_markers.selected_indices))
            glBindVertexArray(0)

        imgui.render()
        impl.render(imgui.get_draw_data())

        glfw.swap_buffers(window)

    print("\n[Application Exit] Starting save process for all point clouds...")
    for pc in point_clouds:
        # Save selected points as before
        pc.save_selected_points()

        # New: Save transformed PLY for registered point clouds
        # Only the source point cloud will have is_registered = True after a successful registration
        if pc.is_registered:
            pc.save_transformed_ply()

    print("[Application Exit] Save process complete.")

    impl.shutdown()
    glfw.terminate()

if __name__ == "__main__":
    main()