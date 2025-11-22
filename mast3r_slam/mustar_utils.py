import os
import time
import pathlib
import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement
import tkinter as tk
from tkinter import messagebox, Label, Toplevel
from PIL import Image, ImageTk
from teaser_python_ply_rt_mixed import register_SfM_SLAM

from mast3r_slam.config import config
from mast3r_slam.geometry import constrain_points_to_ray


def _resolve_logo_path(logo_path: str) -> str:
    p = pathlib.Path(logo_path)

    # 1) Absolute path provided
    if p.is_absolute() and p.exists():
        return str(p)

    # 2) Try project root (parent of mast3r_slam)
    project_root = pathlib.Path(__file__).resolve().parent.parent
    cand = project_root / p
    if cand.exists():
        return str(cand)

    # 3) If only a filename, try project_root/opening_image/<file>
    if not p.parent.parts:
        cand = project_root / "opening_image" / p.name
        if cand.exists():
            return str(cand)

    # 4) Try CWD
    cand = pathlib.Path.cwd() / p
    if cand.exists():
        return str(cand)

    raise FileNotFoundError(f"Logo not found. Tried: {logo_path}, {project_root / p}, {project_root / 'opening_image' / p.name}, {Path.cwd() / p}")


def ask_auto_registration():
    """
    Opens a Tkinter message box to ask the user if they want to run
    automatic registration.
    Returns:
        bool: True if 'Yes' is clicked, False if 'No' or window is closed.
    """
    root = tk.Tk()
    root.withdraw() # Hide the main Tkinter window
    
    result = messagebox.askyesno(
        "MAST3R-SLAM", # Title of the dialog box
        "Do you want to run automatic registration?"
    )
    
    root.destroy() # Destroy the Tkinter root window
    return result
    

def show_loading_screen(stop_event, logo_path):
    """
    Displays a loading screen with a logo and text in a separate Tkinter Toplevel window.
    The screen remains active until stop_event is set.
    """
    loading_root = tk.Tk()
    loading_root.withdraw() # Hide the default root window

    loading_window = Toplevel(loading_root)
    loading_window.title("MAST3R-SLAM")
    loading_window.overrideredirect(True) # Remove window decorations (title bar, buttons)

    # Define desired loading screen window dimensions
    # These will be the maximum dimensions for your logo to fit into.
    TARGET_WINDOW_WIDTH = 600
    TARGET_WINDOW_HEIGHT = 400
    TEXT_HEIGHT_MARGIN = 50 # Space for the "PROCESSING AND LOADING..." text

    try:
        # Construct the absolute path to the logo for robustness
        full_logo_path = _resolve_logo_path(logo_path)
        print(f"[loading] Using logo: {full_logo_path}")
        img = Image.open(full_logo_path)

        # Calculate new dimensions while maintaining aspect ratio
        original_width, original_height = img.size
        
        # Calculate scale factor for logo to fit within TARGET_WINDOW_WIDTH / HEIGHT
        # Considering space for text, so adjust TARGET_WINDOW_HEIGHT for logo area
        max_logo_height = TARGET_WINDOW_HEIGHT - TEXT_HEIGHT_MARGIN

        ratio_w = TARGET_WINDOW_WIDTH / original_width
        ratio_h = max_logo_height / original_height # Use adjusted height for logo

        scale_factor = min(ratio_w, ratio_h)

        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)

        # Resize the image
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS) # Use LANCZOS for high-quality downsampling

        # Convert PIL image to Tkinter PhotoImage
        logo_tk = ImageTk.PhotoImage(img)

        # Create a Label to display the image
        logo_label = Label(loading_window, image=logo_tk, bg="black")
        logo_label.pack(expand=True, fill="both")

        # Adjust window height to fit logo and text
        window_width = new_width
        window_height = new_height + TEXT_HEIGHT_MARGIN # Final window height

    except FileNotFoundError:
        print(f"Error: Logo file not found at {full_logo_path}. Displaying a generic loading screen.")
        # Fallback to a plain dark gray background if logo is not found
        loading_window.config(bg="darkgray")
        window_width = TARGET_WINDOW_WIDTH
        window_height = TARGET_WINDOW_HEIGHT

    except Exception as e:
        print(f"Error loading logo or setting up screen: {e}. Displaying a generic loading screen.")
        # Fallback for other image-related errors
        loading_window.config(bg="darkgray")
        window_width = TARGET_WINDOW_WIDTH
        window_height = TARGET_WINDOW_HEIGHT

    # Center the window
    screen_width = loading_window.winfo_screenwidth()
    screen_height = loading_window.winfo_screenheight()
    x_c = (screen_width / 2) - (window_width / 2)
    y_c = (screen_height / 2) - (window_height / 2)
    loading_window.geometry(f'{window_width}x{window_height}+{int(x_c)}+{int(y_c)}')

    # Overlay "PROCESSING AND LOADING..." text
    text_label = Label(loading_window, text="PROCESSING AND LOADING...", font=("Arial", 16, "bold"), fg="white", bg="black")
    # Place it at the bottom-center of the window
    text_label.place(relx=0.5, rely=1.0, anchor="s") # anchor="s" for bottom-center

    loading_window.attributes("-topmost", True) # Keep the window on top

    # This keeps a reference to the image, preventing it from being garbage collected
    loading_window.logo_tk = logo_tk if 'logo_tk' in locals() else None

    # Keep the window open until the stop_event is set
    while not stop_event.is_set():
        loading_root.update_idletasks()
        loading_root.update()
        time.sleep(0.01) # Small delay to prevent busy-waiting

    loading_root.destroy() # Close the loading screen window
    

def current_point_cloud(keyframes, c_conf_threshold):

    keyframe = keyframes.last_keyframe()
    if config["use_calib"]:
        X_canon = constrain_points_to_ray(
            keyframe.img_shape.flatten()[:2], keyframe.X_canon[None], keyframe.K
        )
        keyframe.X_canon = X_canon.squeeze(0)
    pW = keyframe.T_WC.act(keyframe.X_canon).cpu().numpy().reshape(-1, 3)
    color = (keyframe.uimg.cpu().numpy() * 255).astype(np.uint8).reshape(-1, 3)
    valid = (
        keyframe.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1)
        > c_conf_threshold
    )
    npW = pW[valid]
    ncolor = color[valid]
    
    return current_point_cloud_helper(npW, ncolor)
    

def current_point_cloud_helper(points, colors):
    colors = colors.astype(np.uint8)
    # Combine XYZ and RGB into a structured array
    pcd = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    pcd["x"], pcd["y"], pcd["z"] = points.T
    pcd["red"], pcd["green"], pcd["blue"] = colors.T
    vertex_element = PlyElement.describe(pcd, "vertex")
    return PlyData([vertex_element], text=False)
    

def save_transformed_pre_cloud(static_pre_pcd, trans_pre_cloud, static_pre_pcd_with_interior, static_pre_pcd_with_interior_path):

    # Save the transformed point cloud data to the file.
    # Check if the point cloud contains color information
    if not static_pre_pcd.has_colors():
        print("Warning: The input file does not contain color information.")
        # You can choose to continue (writing only points) or raise an error.
    
    # Create a new point cloud with just the points and colors (if available)
    new_pre_pcd = o3d.geometry.PointCloud()
    new_pre_pcd.points = static_pre_pcd.points
    if static_pre_pcd.has_colors():
        new_pre_pcd.colors = static_pre_pcd.colors

    # Save the new point cloud to file
    o3d.io.write_point_cloud(trans_pre_cloud, new_pre_pcd)
    
    if static_pre_pcd_with_interior is not None:
        # Save the transformed point cloud data to the file.
        # Check if the point cloud contains color information
        if not static_pre_pcd_with_interior.has_colors():
            print("Warning: The input file does not contain color information.")
            # You can choose to continue (writing only points) or raise an error.
    
        # Create a new point cloud with just the points and colors (if available)
        new_pre_pcd_with_int = o3d.geometry.PointCloud()
        new_pre_pcd_with_int.points = static_pre_pcd_with_interior.points
        if static_pre_pcd_with_interior.has_colors():
            new_pre_pcd_with_int.colors = static_pre_pcd_with_interior.colors

        # Save the new point cloud to file
        o3d.io.write_point_cloud(static_pre_pcd_with_interior_path, new_pre_pcd_with_int)
        

def create_ply_from_keyframe(keyframe, c_conf_threshold, filename):
    # Optionally apply calibration if enabled.
    if config["use_calib"]:
        X_canon = constrain_points_to_ray(
            keyframe.img_shape.flatten()[:2], keyframe.X_canon[None], keyframe.K
        )
        keyframe.X_canon = X_canon.squeeze(0)
    
    # Transform keyframe points to world coordinates.
    pW = keyframe.T_WC.act(keyframe.X_canon).cpu().numpy().reshape(-1, 3)
    color = (keyframe.uimg.cpu().numpy() * 255).astype(np.uint8).reshape(-1, 3)
    
    # Determine valid points based on the confidence threshold.
    valid = keyframe.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1) > 0 # c_conf_threshold
    pW_valid = pW[valid]
    color_valid = color[valid]
    
    # Combine the valid XYZ and RGB values into a structured array.
    pcd = np.empty(len(pW_valid),
                   dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    pcd["x"], pcd["y"], pcd["z"] = pW_valid.T
    pcd["red"], pcd["green"], pcd["blue"] = color_valid.T
    
    # Create a PlyElement and PlyData structure.
    vertex_element = PlyElement.describe(pcd, "vertex")
    ply_data = PlyData([vertex_element], text=False)
    
    ply_data.write(filename)
        

def apply_registration_transform(static_pcd, keyframes, last_msg, pre_static_pcd, pre_static_pcd_with_interior=None):
    """
    Saves the static point cloud and the first keyframe's point cloud to temporary PLY files,
    calls the registration function, and then updates the static point cloud with the transformed
    (registered) source point cloud.

    Parameters:
        static_pcd: An object with attributes 'path_to_ply', 'lock', and a method 'get_point_cloud()'.
                    The point cloud data is expected to be a dict with a "points" key.
        keyframes:  A list of keyframe objects; the first keyframe is used for registration.
        last_msg:   An object containing the attribute 'C_conf_threshold' used for the keyframe PLY creation.

    Returns:
        The updated static_pcd object with its point cloud transformed.
    """

    # Build the destination path for the keyframe PLY file.
    dst_path = pathlib.Path(static_pcd.path_to_ply).parent / "keyframe0.ply"
    
    # Get the first keyframe.
    f_keyframe = keyframes.last_keyframe() # [0]
    
    # Create the keyframe PLY file using the confidence threshold.
    create_ply_from_keyframe(f_keyframe, last_msg.C_conf_threshold, dst_path)
    
    # Call the registration function to obtain transformation matrices, scaling factors, and the registered source.
    # Now the registration function returns:
    # T1, T2, S1, S2, FT, registered_source
    T1, T2, S1, S2, FT, registered_source, updated_static_pre_cloud, updated_pre_static_pcd_with_interior = register_SfM_SLAM(static_pcd.path_to_ply, dst_path, pre_static_pcd.path_to_ply, pre_static_pcd_with_interior)
    
    # Convert the registered source (an Open3D point cloud) to a NumPy array of points.
    registered_points = np.asarray(registered_source.points)
    updated_static_pre_cloud_points = np.asarray(updated_static_pre_cloud.points)
    
    if updated_pre_static_pcd_with_interior is not None:
        registered_points_with_interior_points = np.asarray(updated_pre_static_pcd_with_interior.points)
    
    # Update the static_pcd's point cloud safely.
    with static_pcd.lock:
        static_pcd.point_cloud["points"] = registered_points
        pre_static_pcd.point_cloud["points"] = updated_static_pre_cloud_points
        if updated_pre_static_pcd_with_interior is not None:
            pre_static_pcd_with_interior.point_cloud["points"] = registered_points_with_interior_points
        else:
            pre_static_pcd_with_interior = None

    # === SAVE THE REGISTERED static_pcd HERE ===
    _save_shared_pcd(pre_static_pcd_with_interior, pathlib.Path(pre_static_pcd_with_interior.path_to_ply).parent / "temp_key_cloud.ply")
    # ===========================================
    
    return static_pcd, pre_static_pcd, pre_static_pcd_with_interior


# Helper function to save the point cloud (integrate this logic or define it nearby)
def _save_shared_pcd(shared_pcd, output_path):
    """
    Internal helper to save the data stored in a SharedPointCloud object to a PLY file.
    """
    try:
        # 1. Access the point cloud data safely (already updated)
        with shared_pcd.lock:
            points = shared_pcd.point_cloud["points"]
            # Try to get colors, default to None if not present
            colors = shared_pcd.point_cloud.get("colors", None)
        
        if points.size == 0:
            print(f"Error: Point cloud data for {output_path} is empty. Skipping save.")
            return

        # 2. Create an Open3D PointCloud object
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 3. Handle colors
        if colors is not None and colors.shape == points.shape:
            # Assuming colors are often scaled 0-255 if they are in the dictionary
            if colors.max() > 1.0:
                 # Check if the colors array is structured (like from PlyData) or flat
                 if colors.ndim > 1:
                     pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
                 # Handle the case where colors might be flat but still need scaling (less likely here)
                 # else:
                 #     pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
            else:
                pcd.colors = o3d.utility.Vector3dVector(colors)

        # 4. Write the file
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(output_path), pcd)
        print(f"✅ Successfully saved registered static_pcd to: {output_path}")

    except Exception as e:
        print(f"❌ Failed to save point cloud to {output_path}. Error: {e}")