import os
import argparse
import copy
import time
import numpy as np
import open3d as o3d
from teaserpp_python import _teaserpp as teaserpp_python

NOISE_BOUND = 0.0005
N_OUTLIERS = 1700
OUTLIER_TRANSLATION_LB = 0
OUTLIER_TRANSLATION_UB = 0
SCALE_FACTOR = 1.5
PROP = False
RERUN_REGISTRATION = True  # Set this flag to True if you want to run registration again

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
    
def register_colored_icp(source, target, voxel_size=0.05, max_correspondence_distance=0.05, initial_transformation=np.eye(4)):
    """
    Registers two point clouds using the Colored ICP algorithm.

    Parameters:
        source (o3d.geometry.PointCloud): The source point cloud.
        target (o3d.geometry.PointCloud): The target point cloud.
        voxel_size (float): The voxel size for down-sampling.
        max_correspondence_distance (float): Maximum correspondence distance for ICP.
        initial_transformation (numpy.ndarray): Initial transformation matrix (4x4).

    Returns:
        reg_result (o3d.pipelines.registration.RegistrationResult): The registration result.
        transformed_source (o3d.geometry.PointCloud): The transformed source point cloud.
        target (o3d.geometry.PointCloud): The original target point cloud.
    """
    # Downsample the point clouds for efficiency
    source_down = source.voxel_down_sample(voxel_size)
    target_down = target.voxel_down_sample(voxel_size)

    # Estimate normals for both down-sampled point clouds (required for Colored ICP)
    radius_normal = voxel_size * 2.0
    source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    # Define the ICP convergence criteria
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=1e-6,
        relative_rmse=1e-6,
        max_iteration=50
    )

    # Perform Colored ICP registration using the down-sampled clouds with normals
    reg_result = o3d.pipelines.registration.registration_colored_icp(
        source=source_down,
        target=target_down,
        max_correspondence_distance=max_correspondence_distance,
        init=initial_transformation,
        criteria=criteria
    )

    # Use deepcopy to create a copy of the original source cloud for transformation,
    # since the CUDA point cloud does not support the copy() method.
    transformed_source = copy.deepcopy(source)
    transformed_source.transform(reg_result.transformation)

    return reg_result, transformed_source, target

def get_angular_error(R_exp, R_est):
    """
    Calculate angular error
    """
    return abs(np.arccos(min(max(((np.matmul(R_exp.T, R_est)).trace() - 1) / 2, -1.0), 1.0)));
    
# ---------------------------------------------------------
# Helper functions for virtual camera sampling and projection
# ---------------------------------------------------------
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

def get_camera_extrinsic(camera_position, target=np.array([0, 0, 0]), up=np.array([0, 1, 0])):
    """
    Returns the world-to-camera extrinsic matrix.
    """
    T_cam_to_world = look_at(camera_position, target, up)
    T_world_to_cam = np.linalg.inv(T_cam_to_world)
    return T_world_to_cam

def sample_camera_positions_on_sphere(num_cameras, radius, target=np.array([0, 0, 0])):
    """
    Randomly sample num_cameras positions on a sphere of given radius centered at target.
    """
    camera_positions = []
    for i in range(num_cameras):
        theta = np.random.uniform(0, 2 * np.pi)
        phi = np.arccos(np.random.uniform(-1, 1))
        x = radius * np.sin(phi) * np.cos(theta)
        y = radius * np.sin(phi) * np.sin(theta)
        z = radius * np.cos(phi)
        camera_positions.append(np.array([x, y, z]) + target)
    return camera_positions

def project_points(points, extrinsic):
    """
    Projects 3D points to 2D using a simple pinhole model.
    points: expected as a 3xN numpy array.
    extrinsic: world-to-camera transformation (4x4).
    Returns a 2xN array of projected points (x/z, y/z).
    """
    # Convert to homogeneous coordinates
    ones = np.ones((1, points.shape[1]))
    homo_points = np.vstack((points, ones))
    cam_coords = extrinsic @ homo_points  # 4xN
    # Avoid division by zero (assume points are in front of the camera, so z>0)
    x_proj = cam_coords[0, :] / cam_coords[2, :]
    y_proj = cam_coords[1, :] / cam_coords[2, :]
    proj = np.vstack((x_proj, y_proj))
    return proj

def projection_variance(proj):
    """
    Computes a simple variance metric (sum of variances in x and y) for the 2D projected points.
    proj: 2xN numpy array.
    """
    var_x = np.var(proj[0, :])
    var_y = np.var(proj[1, :])
    return var_x + var_y



def register_SfM_SLAM(src_path, dst_path, trans_pre_cloud_refined=None, pre_static_pcd_with_interior=None):
    print("==================================================")
    print("        TEASER++ Python registration example      ")
    print("==================================================")
    
    if trans_pre_cloud_refined is not None:
        # load the pre-operative point cloud
        static_pre_cloud_path = extract_and_save_ply(trans_pre_cloud_refined)
        static_pre_cloud = o3d.io.read_point_cloud(static_pre_cloud_path)
        
    if pre_static_pcd_with_interior is not None:
        # load the pre-operative point cloud with interior
        pre_static_pcd_with_interior_path = extract_and_save_ply(pre_static_pcd_with_interior.path_to_ply)
        pre_static_pcd_with_interior_pt = o3d.io.read_point_cloud(pre_static_pcd_with_interior_path)
    
    # Extract points and color information and write a new PLY file
    extracted_file_src = extract_and_save_ply(src_path)
    src_cloud = o3d.io.read_point_cloud(extracted_file_src)
    # Downsample the point cloud to reduce the number of points (adjust voxel_size as needed)
    # Option 2: Randomly select 10% of the points
    if PROP:
        points = np.asarray(src_cloud.points)
        num_points = len(points)
        num_sample = int(num_points * 0.005)
        # Get 10% random indices without replacement
        indices = np.random.choice(num_points, num_sample, replace=False)
        # Select the sampled points (and corresponding colors, normals, etc.)
        src_cloud = src_cloud.select_by_index(indices)
    else:
        src_cloud = src_cloud.voxel_down_sample(voxel_size=0.05)
        
    centroid_src = src_cloud.get_center()
    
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
        dst_cloud = dst_cloud.voxel_down_sample(voxel_size=0.05)
        
    centroid_dst = dst_cloud.get_center()
    
    src_cloud.translate(centroid_dst - centroid_src)
    
    # o3d.visualization.draw_geometries([src_cloud], window_name="Source Point Cloud")
    src = np.transpose(np.asarray(src_cloud.points))
    N = src.shape[1]
    
    # o3d.visualization.draw_geometries([dst_cloud], window_name="Destination Point Cloud")
    dst = np.transpose(np.asarray(dst_cloud.points))

    # Populating the parameters
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.cbar2 = 1
    solver_params.noise_bound = NOISE_BOUND
    solver_params.estimate_scaling = True
    # solver_params.rotation_estimation_algorithm = teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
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
                                      
        #------------------------------------------------------------------------#
        #------------------------ Display color point clouds --------------------#
        
        extracted_file_src = extract_and_save_ply(src_path)     
        extracted_file_src_color = o3d.io.read_point_cloud(extracted_file_src) 
        extracted_file_dst = extract_and_save_ply(dst_path)        
        extracted_file_dst_color = o3d.io.read_point_cloud(extracted_file_dst)
        
        # extracted_file_src_color = extracted_file_src_color.voxel_down_sample(voxel_size=0.05)
        # extracted_file_dst_color = extracted_file_dst_color.voxel_down_sample(voxel_size=0.05)
        
        extracted_file_src_color.translate(centroid_dst - centroid_src)
        
        extracted_file_src_color.scale(solution.scale, center=extracted_file_src_color.get_center())
        
        extracted_file_src_color.transform(transformation_est)
        extracted_file_src_color.transform(transformation_est2)
        
        # Compute and shift centroids
        src_centroid_trans = extracted_file_src_color.get_center()
        # dst_centroid = extracted_file_dst_color.get_center()

        # Compute translation to align source centroid to destination centroid
        centroid_shift_trans = centroid_dst - src_centroid_trans

        # Apply the translation to the source point cloud
        extracted_file_src_color.translate(centroid_shift_trans)  
        
        # Perform registration
        reg_result, registered_source, target_pcd = register_colored_icp(extracted_file_src_color, extracted_file_dst_color)

        # Print the transformation matrix
        print("Transformation Matrix:\n", reg_result.transformation)
        
        # Apply the same sequence of transformations upon static_pre_cloud
        if trans_pre_cloud_refined is not None:
        
            static_pre_cloud.translate(centroid_dst - centroid_src)
            
            static_pre_cloud.scale(solution.scale, center=centroid_dst)
            # static_pre_cloud.scale(solution2.scale, center=centroid_dst)
            
            static_pre_cloud.transform(transformation_est)
            static_pre_cloud.transform(transformation_est2)
            
            static_pre_cloud.translate(centroid_shift_trans)
        
            static_pre_cloud.transform(reg_result.transformation)
        else:
            static_pre_cloud = None
            
        if pre_static_pcd_with_interior is not None:
        
            pre_static_pcd_with_interior_pt.translate(centroid_dst - centroid_src)
            
            pre_static_pcd_with_interior_pt.scale(solution.scale, center=centroid_dst)
            
            pre_static_pcd_with_interior_pt.transform(transformation_est)
            pre_static_pcd_with_interior_pt.transform(transformation_est2)
            
            pre_static_pcd_with_interior_pt.translate(centroid_shift_trans)
        
            pre_static_pcd_with_interior_pt.transform(reg_result.transformation)
        else:
            pre_static_pcd_with_interior_pt = None
                                      
    return transformation_est, transformation_est2, solution.scale, solution2.scale, reg_result.transformation, registered_source, static_pre_cloud, pre_static_pcd_with_interior_pt