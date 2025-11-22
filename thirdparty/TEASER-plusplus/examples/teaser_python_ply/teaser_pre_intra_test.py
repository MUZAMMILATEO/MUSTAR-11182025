import os
import argparse
import copy
import time
import numpy as np
import open3d as o3d
import teaserpp_python

NOISE_BOUND = 0.0005
N_OUTLIERS = 1700
OUTLIER_TRANSLATION_LB = 0
OUTLIER_TRANSLATION_UB = 0
SCALE_FACTOR = 1.5
PROP = False
RERUN_REGISTRATION = True  # Set this flag to True if you want to run registration again

def register_and_visualize(final_aligned_src_cloud, dst_cloud, threshold=0.02):
    """
    Registers two point clouds (source and destination) using ICP and displays the result.
    
    Parameters:
    - final_aligned_src_cloud: open3d.geometry.PointCloud
        The source point cloud (downsampled) that will be transformed.
    - dst_cloud: open3d.geometry.PointCloud
        The destination point cloud (downsampled) used as reference.
    - threshold: float
        Maximum correspondence points-pair distance. Adjust according to the scale of your data.
    
    Returns:
    - transformation: 4x4 numpy.ndarray
        The transformation matrix computed by ICP.
    """
    # Initial transformation guess (identity matrix)
    trans_init = np.identity(4)
    
    # Run ICP registration
    reg_p2p = o3d.pipelines.registration.registration_icp(
        final_aligned_src_cloud, dst_cloud, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    
    print("Estimated Transformation Matrix:")
    print(reg_p2p.transformation)
    
    # Transform the source cloud with the computed transformation
    final_aligned_src_cloud.transform(reg_p2p.transformation)
    
    # Optionally, color the point clouds differently for visualization
    final_aligned_src_cloud.paint_uniform_color([1, 0, 0])  # Red for source
    dst_cloud.paint_uniform_color([0, 1, 0])  # Green for destination
    
    # Visualize the registered point clouds together
    # o3d.visualization.draw_geometries([final_aligned_src_cloud, dst_cloud])
    
    return reg_p2p.transformation
    
def register_and_visualize_multiscale(final_aligned_src_cloud, dst_cloud, thresholds=[0.05, 0.02, 0.01], max_iter=[50, 30, 14]):
    """
    Registers two point clouds (source and destination) using multi-scale ICP and displays the result.
    
    Parameters:
    - final_aligned_src_cloud: open3d.geometry.PointCloud
        The source point cloud (downsampled) that will be transformed.
    - dst_cloud: open3d.geometry.PointCloud
        The destination point cloud (downsampled) used as reference.
    - thresholds: list of float, optional
        List of maximum correspondence distances for each ICP scale (coarse-to-fine). 
        Defaults to [0.05, 0.02, 0.01].
    - max_iter: list of int, optional
        List of maximum iterations for each ICP round. 
        Defaults to [50, 30, 14].
    
    Returns:
    - transformation: 4x4 numpy.ndarray
        The cumulative transformation matrix computed by multi-scale ICP.
    """
    # Initial transformation guess (identity matrix)
    transformation = np.identity(4)
    
    # Multi-scale ICP registration: coarse-to-fine approach
    for scale, (th, iterations) in enumerate(zip(thresholds, max_iter), start=1):
        print(f"Scale {scale}: threshold = {th}, max_iterations = {iterations}")
        reg = o3d.pipelines.registration.registration_icp(
            final_aligned_src_cloud, dst_cloud, th, transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iterations)
        )
        transformation = reg.transformation
        print(f"Transformation at scale {scale}:")
        print(transformation)
    
    # Transform the source cloud with the final cumulative transformation
    final_aligned_src_cloud.transform(transformation)
    
    # Color the point clouds for visualization (source in red, destination in green)
    final_aligned_src_cloud.paint_uniform_color([1, 0, 0])
    dst_cloud.paint_uniform_color([0, 1, 0])
    
    # Visualize the registered point clouds together
    # o3d.visualization.draw_geometries([final_aligned_src_cloud, dst_cloud])
    
    return transformation, final_aligned_src_cloud

def teaser_transformation(src_cloud, dst_cloud, solver_params=None):
    # Use the updated (aligned and scaled) source cloud
    updated_src = np.transpose(np.asarray(src_cloud.points))
    dst_cloud   = np.transpose(np.asarray(dst_cloud.points))
    # You can reuse the same destination cloud points as before
    # Create a new solver instance (or re-use the old parameters)
    solver = teaserpp_python.RobustRegistrationSolver(solver_params)
    start = time.time()
    solver.solve(updated_src, dst_cloud)
    end = time.time()
    solution = solver.getSolution()

    print("=====================================")
    print("          TEASER++ Rerun Results           ")
    print("=====================================")
    print("Estimated rotation: ")
    print(solution.rotation)
    print("Estimated translation: ")
    print(solution.translation)
    print("Time taken (s): ", end - start)
        
    # Compute the new transformation matrix from the re-run solution
    transformation_est = np.eye(4)
    transformation_est[:3, :3] = solution.rotation
    transformation_est[:3, 3] = solution.translation

    # Transform the updated source cloud with the new transformation
    final_src_cloud = copy.deepcopy(src_cloud)
    final_src_cloud.transform(transformation_est)
    
    return transformation_est, final_src_cloud
    
def extract_and_save_ply(input_file):
    """
    Reads the input PLY file, extracts point and color information,
    and writes a new PLY file (named 'extracted_pointcloud.ply') in the same folder.
    """
    # Read the point cloud using Open3D
    pcd = o3d.io.read_point_cloud(input_file)
    
    # Check if the point cloud contains color information
    if not pcd.has_colors():
        print("Warning: The input file does not contain color information.")
        # You can choose to continue (writing only points) or raise an error.
    
    # Create a new point cloud with just the points and colors (if available)
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = pcd.points
    if pcd.has_colors():
        new_pcd.colors = pcd.colors

    # Determine the output file path (saved in the same folder as the input)
    folder = os.path.dirname(os.path.abspath(input_file))
    output_file = os.path.join(folder, "extracted_pointcloud.ply")

    # Save the new point cloud to file
    o3d.io.write_point_cloud(output_file, new_pcd)
    print("Extracted point cloud saved at:", output_file)
    
    return output_file

def get_angular_error(R_exp, R_est):
    """
    Calculate angular error
    """
    return abs(np.arccos(min(max(((np.matmul(R_exp.T, R_est)).trace() - 1) / 2, -1.0), 1.0)));
    
# Helper function to create a simple camera frustum (if not already defined)
def create_camera_frustum(scale=0.1, color=[0, 0, 1]):
    import numpy as np
    import open3d as o3d
    # Define a simple frustum: the camera center at (0,0,0) and a square at z=1.
    pts = np.array([
        [0, 0, 0],
        [-0.5, -0.5, 1],
        [0.5, -0.5, 1],
        [0.5, 0.5, 1],
        [-0.5, 0.5, 1]
    ]) * scale
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=o3d.utility.Vector2iVector(lines)
    )
    ls.colors = o3d.utility.Vector3dVector([color for _ in lines])
    return ls
    
# --- Helper: Generate Fibonacci sphere points (unit sphere) ---
def fibonacci_sphere(samples):
    points = []
    golden_angle = np.pi * (3. - np.sqrt(5.))
    for i in range(samples):
        y = 1 - (i / float(samples - 1)) * 2  # y goes from 1 to -1
        radius = np.sqrt(1 - y * y)
        theta = golden_angle * i
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        points.append([x, y, z])
    return np.array(points)

# --- Helper: Get camera-to-world transformation with forward vector = (target - pos) ---
def get_camera_extrinsic_towards_target(camera_position, target, up=np.array([0, 1, 0])):
    # Compute forward direction as (target - camera_position)
    forward = target - camera_position
    forward = forward / np.linalg.norm(forward)
    # Compute right and corrected up vectors
    right = np.cross(up, forward)
    right = right / np.linalg.norm(right)
    true_up = np.cross(forward, right)
    # Construct rotation matrix such that:
    #   x-axis = right, y-axis = true_up, z-axis = forward.
    R = np.column_stack((right, true_up, forward))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = camera_position
    return T  # This is the camera-to-world transformation.
    
def look_at(camera_position, target=np.array([0, 0, 0]), up=np.array([0, 1, 0])):
    """
    Compute a camera-to-world transformation (4x4) that places the camera at camera_position looking at target.
    """
    # The new z-axis is the (normalized) direction from target to camera.
    z_axis = camera_position - target
    z_axis = z_axis / np.linalg.norm(z_axis)
    # The x-axis is perpendicular to up and z_axis.
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    # Recompute y-axis so that it is orthogonal to both z and x.
    y_axis = np.cross(z_axis, x_axis)
    
    T = np.eye(4)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = camera_position
    return T  # This is camera-to-world transformation.

def pre_intra_reg(src_path:str, dst_path:str, interior_path:str = None, src_down:float = 0.05, dst_down:float = 0.009):
    print("==================================================")
    print("        TEASER++ Python registration example      ")
    print("==================================================")

    # Load ply file
    extracted_file_src = extract_and_save_ply(src_path)
    src_cloud = o3d.io.read_point_cloud(extracted_file_src)
    # Downsample the point cloud to reduce the number of points (adjust voxel_size as needed)
    # Option 2: Randomly select 10% of the points
    if PROP:
        points = np.asarray(src_cloud.points)
        num_points = len(points)
        num_sample = int(num_points * 0.01)
        # Get 10% random indices without replacement
        indices = np.random.choice(num_points, num_sample, replace=False)
        # Select the sampled points (and corresponding colors, normals, etc.)
        src_cloud = src_cloud.select_by_index(indices)
    else:
        src_cloud = src_cloud.voxel_down_sample(voxel_size=src_down)
    # o3d.visualization.draw_geometries([src_cloud], window_name="Source Point Cloud")
    src = np.transpose(np.asarray(src_cloud.points))
    N = src.shape[1]
    
    # Load the destination point cloud from a separate file
    extracted_file_dst = extract_and_save_ply(dst_path)
    dst_cloud = o3d.io.read_point_cloud(extracted_file_dst)
    # Optionally, downsample the destination as well (adjust voxel_size as needed)
    if PROP:
        dst_points = np.asarray(dst_cloud.points)
        num_dst_points = len(dst_points)
        num_sample_dst = int(num_dst_points * 0.01)
        dst_indices = np.random.choice(num_dst_points, num_sample_dst, replace=False)
        dst_cloud = dst_cloud.select_by_index(dst_indices)
    else:
        dst_cloud = dst_cloud.voxel_down_sample(voxel_size=dst_down)
    # o3d.visualization.draw_geometries([dst_cloud], window_name="Destination Point Cloud")
    dst = np.transpose(np.asarray(dst_cloud.points))

    # Populating the parameters
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.cbar2 = 1
    solver_params.noise_bound = NOISE_BOUND
    solver_params.estimate_scaling = True
    solver_params.rotation_estimation_algorithm = teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    solver_params.rotation_gnc_factor = 1.4
    solver_params.rotation_max_iterations = 100
    solver_params.rotation_cost_threshold = 1e-12

    solver = teaserpp_python.RobustRegistrationSolver(solver_params)
    start = time.time()
    solver.solve(src, dst)
    end = time.time()

    solution = solver.getSolution()

    print("=====================================")
    print("          TEASER++ Results           ")
    print("=====================================")

    print("Estimated rotation: ")
    print(solution.rotation)

    print("Estimated translation: ")
    print(solution.translation)
    
    print("Estimated scaling factor: ")
    print(solution.scale)

    print("Number of correspondences: ", N)
    print("Number of outliers: ", N_OUTLIERS)
    print("Time taken (s): ", end - start)
    
    # Compute the estimated transformation matrix from the solution
    transformation_est = np.eye(4)
    transformation_est[:3, :3] = solution.rotation
    transformation_est[:3, 3] = solution.translation

    # Transform the original source cloud with the estimated transformation
    aligned_src_cloud = copy.deepcopy(src_cloud)
    aligned_src_cloud.transform(transformation_est)

    # Optionally, color the clouds for better visualization: red for the aligned source, green for the destination
    aligned_src_cloud.paint_uniform_color([1, 0, 0])  # red
    dst_cloud.paint_uniform_color([0, 1, 0])            # green

    # Display the registered (aligned) point clouds together
    # o3d.visualization.draw_geometries([aligned_src_cloud, dst_cloud], window_name="Registered Point Clouds")
    
    # Apply the computed scaling factor to the source cloud
    aligned_src_cloud.scale(solution.scale, center=aligned_src_cloud.get_center())
    
    # Optionally, color the clouds for better visualization: red for the aligned source, green for the destination
    aligned_src_cloud.paint_uniform_color([1, 0, 0])  # red
    dst_cloud.paint_uniform_color([0, 1, 0])            # green

    # Display the registered (aligned) point clouds together
    # o3d.visualization.draw_geometries([aligned_src_cloud, dst_cloud], window_name="Registered Point Clouds")
    
    # Compute the difference between the registered point clouds
    distances = np.asarray(aligned_src_cloud.compute_point_cloud_distance(dst_cloud))
    mean_distance = distances.mean()
    max_distance = distances.max()
    print("Mean distance between registered clouds: {:.6f} m".format(mean_distance))
    print("Maximum distance between registered clouds: {:.6f} m".format(max_distance))

    if RERUN_REGISTRATION:
        print("\nRe-running registration on the updated source point cloud...")

        # Use the updated (aligned and scaled) source cloud
        updated_src = np.transpose(np.asarray(aligned_src_cloud.points))
        # You can reuse the same destination cloud points as before
        # Create a new solver instance (or re-use the old parameters)
        solver2 = teaserpp_python.RobustRegistrationSolver(solver_params)
        start2 = time.time()
        solver2.solve(updated_src, dst)
        end2 = time.time()
        solution2 = solver2.getSolution()

        print("=====================================")
        print("          TEASER++ Rerun Results           ")
        print("=====================================")
        print("Estimated rotation: ")
        print(solution2.rotation)
        print("Estimated translation: ")
        print(solution2.translation)
        print("Estimated scaling factor: ")
        print(solution2.scale)
        print("Time taken (s): ", end2 - start2)
        
        # Compute the new transformation matrix from the re-run solution
        transformation_est2 = np.eye(4)
        transformation_est2[:3, :3] = solution2.rotation
        transformation_est2[:3, 3] = solution2.translation

        # Transform the updated source cloud with the new transformation
        final_aligned_src_cloud = copy.deepcopy(aligned_src_cloud)
        final_aligned_src_cloud.transform(transformation_est2)

        # Optionally, apply the computed scaling factor from the re-run registration
        final_aligned_src_cloud.scale(solution2.scale, center=final_aligned_src_cloud.get_center())

        # Color the final point clouds for visualization (red for the final aligned source, green for the destination)
        final_aligned_src_cloud.paint_uniform_color([1, 0, 0])  # red
        dst_cloud.paint_uniform_color([0, 1, 0])                # green

        # Display the final registered point clouds
        # o3d.visualization.draw_geometries([final_aligned_src_cloud, dst_cloud],
        #                               window_name="Final Registered Point Clouds")
                                      
        regp2p, p2p_aligned_src_cloud = register_and_visualize_multiscale(final_aligned_src_cloud, dst_cloud)
        
        regp2p2, p2p_aligned_src_cloud2 = register_and_visualize_multiscale(p2p_aligned_src_cloud, dst_cloud)
        
        
        print("############### Registration Process Complete ####################")
        print("------------------------------------------------------------------")
        
        #------------------ Final registration display -------------------------#
        extracted_file_src = extract_and_save_ply(src_path)
        extracted_file_src_color = o3d.io.read_point_cloud(extracted_file_src)    
        extracted_file_dst = extract_and_save_ply(dst_path) 
        extracted_file_dst_color = o3d.io.read_point_cloud(extracted_file_dst)
        
        extracted_file_src_color = extracted_file_src_color.voxel_down_sample(voxel_size=0.015)    # voxel_size=0.005
        extracted_file_dst_color = extracted_file_dst_color.voxel_down_sample(voxel_size=0.005)    # voxel_size=0.015

        extracted_file_dst_color.transform(np.linalg.inv(regp2p2))
        extracted_file_dst_color.transform(np.linalg.inv(regp2p))
        
        extracted_file_dst_color.scale(1/solution2.scale, center=(0,0,0)) # extracted_file_dst_color.get_center())
        extracted_file_dst_color.scale(1/solution.scale, center=(0,0,0)) # extracted_file_dst_color.get_center())
        
        extracted_file_src_color.scale(1, center=(0,0,0))
        
        extracted_file_dst_color.transform(np.linalg.inv(transformation_est2))
        extracted_file_dst_color.transform(np.linalg.inv(transformation_est))
        
        # o3d.visualization.draw_geometries([extracted_file_src_color, extracted_file_dst_color],
        #                               window_name="Final Registered Color Point Clouds")  
        
        # --- SAVE the fully-registered static_pre_pcd to disk --- DELETE ONCE VERIFIED---|
        o3d.io.write_point_cloud("aligned_static_pre_original.ply", extracted_file_dst_color)
        print("Wrote aligned_static_pre.ply") 
        
        o3d.io.write_point_cloud("extracted_file_src_color_original.ply", extracted_file_src_color)
        print("Wrote aligned_static_pre.ply") 
        # --------------------------------------------------------------------------------|
        
        if os.path.exists(interior_path):
            extracted_file_int = extract_and_save_ply(interior_path)
            extracted_file_int_color = o3d.io.read_point_cloud(extracted_file_int) 
            # extracted_file_int_color = extracted_file_int_color.voxel_down_sample(voxel_size=0.005)
            
            extracted_file_int_color.transform(np.linalg.inv(regp2p2))
            extracted_file_int_color.transform(np.linalg.inv(regp2p))
            
            extracted_file_int_color.scale(1/solution2.scale, center=(0,0,0)) # extracted_file_int_color.get_center())
            extracted_file_int_color.scale(1/solution.scale, center=(0,0,0)) # extracted_file_int_color.get_center())
        
            extracted_file_int_color.transform(np.linalg.inv(transformation_est2))
            extracted_file_int_color.transform(np.linalg.inv(transformation_est))
            
            # --- SAVE the fully-registered static_pre_pcd_with_interior to disk --- DELETE ONCE VERIFIED---|
            o3d.io.write_point_cloud("aligned_static_pre_with_interior_original.ply", extracted_file_int_color)
            print("Wrote aligned_static_pre_with_interior.ply")
            # --------------------------------------------------------------------------------|
               
        else:
            extracted_file_int_color = None
            
            
        # 1. Compute centroids
        centroid_src = extracted_file_src_color.get_center()
        centroid_dst = extracted_file_dst_color.get_center()
        
        # 2. Compute translation vector
        translation = centroid_src - centroid_dst
                                      
        return transformation_est, transformation_est2, solution.scale, solution2.scale, regp2p2, extracted_file_dst_color, extracted_file_int_color
        
def pre_intra_reg_refine(src_path:str, dst_path:str, src_down:float = 0.05, dst_down:float = 0.009, interior_path:str = None):
    print("==================================================")
    print("        R-TEASER++ Python registration      ")
    print("==================================================")

    # Load ply file
    extracted_file_src = extract_and_save_ply(src_path)
    src_cloud = o3d.io.read_point_cloud(extracted_file_src)
    # Downsample the point cloud to reduce the number of points (adjust voxel_size as needed)
    # Option 2: Randomly select 10% of the points
    if PROP:
        points = np.asarray(src_cloud.points)
        num_points = len(points)
        num_sample = int(num_points * 0.01)
        # Get 10% random indices without replacement
        indices = np.random.choice(num_points, num_sample, replace=False)
        # Select the sampled points (and corresponding colors, normals, etc.)
        src_cloud = src_cloud.select_by_index(indices)
    else:
        if src_down > 0:
            src_cloud = src_cloud.voxel_down_sample(voxel_size=src_down)
    # o3d.visualization.draw_geometries([src_cloud], window_name="Source Point Cloud")
    src = np.transpose(np.asarray(src_cloud.points))
    N = src.shape[1]
    
    # Load the destination point cloud from a separate file
    extracted_file_dst = extract_and_save_ply(dst_path)
    dst_cloud = o3d.io.read_point_cloud(extracted_file_dst)
    # Optionally, downsample the destination as well (adjust voxel_size as needed)
    if PROP:
        dst_points = np.asarray(dst_cloud.points)
        num_dst_points = len(dst_points)
        num_sample_dst = int(num_dst_points * 0.01)
        dst_indices = np.random.choice(num_dst_points, num_sample_dst, replace=False)
        dst_cloud = dst_cloud.select_by_index(dst_indices)
    else:
        if dst_down > 0:
          dst_cloud = dst_cloud.voxel_down_sample(voxel_size=dst_down)
    # o3d.visualization.draw_geometries([dst_cloud], window_name="Destination Point Cloud")
    dst = np.transpose(np.asarray(dst_cloud.points))

    regp2p, aligned_src_cloud = register_and_visualize_multiscale(src_cloud, dst_cloud)
    
    if os.path.exists(interior_path):
        extracted_file_int = extract_and_save_ply(interior_path)
        int_cloud = o3d.io.read_point_cloud(extracted_file_int)  
        
        int_cloud.transform(regp2p)
    else:
         int_cloud = None  
    
    return aligned_src_cloud, int_cloud
    