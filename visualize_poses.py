import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import yaml

def parse_opencv_yaml(filename):
    """Parse OpenCV YAML format"""
    import re
    
    with open(filename, 'r') as f:
        content = f.read()
    
    # Remove OpenCV YAML header
    content = re.sub(r'%YAML:.*?\n', '', content)
    content = re.sub(r'---\n', '', content)
    
    # Remove OpenCV-specific tags
    content = re.sub(r'!!opencv-matrix', '', content)
    
    # Parse the content
    data = yaml.safe_load(content)
    return data

def parse_opencv_matrix(matrix_node):
    """Parse OpenCV YAML matrix format"""
    if isinstance(matrix_node, dict):
        rows = matrix_node['rows']
        cols = matrix_node['cols']
        data = matrix_node['data']
        return np.array(data).reshape(rows, cols)
    return np.array(matrix_node)

def draw_camera(ax, R, t, scale=30, color='blue', label=None):
    """Draw a camera frustum in 3D"""
    # Camera position in world coordinates
    cam_pos = -R.T @ t
    
    # Define camera frustum in camera coordinates
    frustum_size = scale * 0.5
    depth = scale * 0.8
    
    # Frustum points in camera frame
    points_cam = np.array([
        [0, 0, 0],  # Camera center
        [-frustum_size, -frustum_size, depth],  # Bottom-left
        [frustum_size, -frustum_size, depth],   # Bottom-right
        [frustum_size, frustum_size, depth],    # Top-right
        [-frustum_size, frustum_size, depth]    # Top-left
    ]).T
    
    # Transform to world coordinates
    points_world = R.T @ (points_cam - t)
    
    # Draw camera center
    ax.scatter(*cam_pos.flatten(), c=color, s=100, marker='o', 
               edgecolors='black', linewidths=2, label=label)
    
    # Draw frustum edges
    for i in range(1, 5):
        ax.plot([cam_pos[0, 0], points_world[0, i]],
                [cam_pos[1, 0], points_world[1, i]],
                [cam_pos[2, 0], points_world[2, i]], 
                c=color, linewidth=1.5, alpha=0.6)
    
    # Draw frustum base
    for i in range(1, 5):
        next_i = i + 1 if i < 4 else 1
        ax.plot([points_world[0, i], points_world[0, next_i]],
                [points_world[1, i], points_world[1, next_i]],
                [points_world[2, i], points_world[2, next_i]], 
                c=color, linewidth=1.5, alpha=0.6)
    
    # Draw camera axes
    axis_length = scale * 0.4
    axes = np.eye(3) * axis_length
    axes_world = R.T @ axes
    
    # X-axis (red), Y-axis (green), Z-axis (blue)
    colors_axes = ['red', 'green', 'blue']
    for i, col in enumerate(colors_axes):
        ax.plot([cam_pos[0, 0], cam_pos[0, 0] + axes_world[0, i]],
                [cam_pos[1, 0], cam_pos[1, 0] + axes_world[1, i]],
                [cam_pos[2, 0], cam_pos[2, 0] + axes_world[2, i]], 
                c=col, linewidth=2, alpha=0.8)
    
    return cam_pos

def draw_chessboard(ax, board_width=9, board_height=6, square_size=25):
    """Draw the chessboard at the origin"""
    # Chessboard corners
    width = board_width * square_size
    height = board_height * square_size
    
    corners = np.array([
        [0, 0, 0],
        [width, 0, 0],
        [width, height, 0],
        [0, height, 0]
    ])
    
    # Draw chessboard plane
    verts = [list(zip(corners[:, 0], corners[:, 1], corners[:, 2]))]
    poly = Poly3DCollection(verts, alpha=0.3, facecolor='gray', edgecolor='black', linewidths=2)
    ax.add_collection3d(poly)
    
    # Draw chessboard grid
    for i in range(board_width + 1):
        x = i * square_size
        ax.plot([x, x], [0, height], [0, 0], 'k-', linewidth=0.5, alpha=0.5)
    
    for i in range(board_height + 1):
        y = i * square_size
        ax.plot([0, width], [y, y], [0, 0], 'k-', linewidth=0.5, alpha=0.5)
    
    # Draw world coordinate axes at origin
    axis_length = square_size * 2
    ax.plot([0, axis_length], [0, 0], [0, 0], 'r-', linewidth=3, label='World X')
    ax.plot([0, 0], [0, axis_length], [0, 0], 'g-', linewidth=3, label='World Y')
    ax.plot([0, 0], [0, 0], [0, axis_length], 'b-', linewidth=3, label='World Z')
    
    # Mark origin
    ax.scatter([0], [0], [0], c='black', s=200, marker='o', 
               edgecolors='yellow', linewidths=3, label='World Origin')

def visualize_camera_poses(extrinsics_file='extrinsics.yml', calibration_file='calibration.yml'):
    """Main visualization function"""
    # Load extrinsics with OpenCV YAML parser
    extrinsics_data = parse_opencv_yaml(extrinsics_file)
    
    # Load calibration for board dimensions
    calibration_data = parse_opencv_yaml(calibration_file)
    
    board_width = calibration_data.get('board_width', 9)
    board_height = calibration_data.get('board_height', 6)
    square_size = calibration_data.get('square_size', 25)
    
    # Create figure
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    # Draw chessboard
    draw_chessboard(ax, board_width, board_height, square_size)
    
    # Get colors for cameras
    num_cameras = len(extrinsics_data['images'])
    colors = plt.cm.rainbow(np.linspace(0, 1, num_cameras))
    
    camera_positions = []
    
    # Draw each camera
    for idx, img_data in enumerate(extrinsics_data['images']):
        R = parse_opencv_matrix(img_data['rotation_matrix'])
        tvec = parse_opencv_matrix(img_data['translation_vector'])
        
        image_name = img_data['image_path'].split('/')[-1]
        
        cam_pos = draw_camera(ax, R, tvec, scale=square_size*1.5, 
                             color=colors[idx], 
                             label=f'Cam {idx+1}: {image_name}')
        camera_positions.append(cam_pos.flatten())
        
        # Add text label
        ax.text(cam_pos[0, 0], cam_pos[1, 0], cam_pos[2, 0] + square_size*0.5, 
                f'{idx+1}', fontsize=12, weight='bold')
    
    # Set labels and title
    ax.set_xlabel('X (mm)', fontsize=12, weight='bold')
    ax.set_ylabel('Y (mm)', fontsize=12, weight='bold')
    ax.set_zlabel('Z (mm)', fontsize=12, weight='bold')
    ax.set_title('Camera Poses Relative to Chessboard\n', 
                 fontsize=14, weight='bold')
    
    # Set equal aspect ratio
    camera_positions = np.array(camera_positions)
    max_range = np.array([
        camera_positions[:, 0].max() - camera_positions[:, 0].min(),
        camera_positions[:, 1].max() - camera_positions[:, 1].min(),
        camera_positions[:, 2].max() - camera_positions[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (camera_positions[:, 0].max() + camera_positions[:, 0].min()) * 0.5
    mid_y = (camera_positions[:, 1].max() + camera_positions[:, 1].min()) * 0.5
    mid_z = (camera_positions[:, 2].max() + camera_positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Add legend
    ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Print camera statistics
    print("\n" + "="*60)
    print("CAMERA POSE STATISTICS")
    print("="*60)
    for idx, img_data in enumerate(extrinsics_data['images']):
        R = parse_opencv_matrix(img_data['rotation_matrix'])
        tvec = parse_opencv_matrix(img_data['translation_vector'])
        cam_pos = -R.T @ tvec
        
        image_name = img_data['image_path'].split('/')[-1]
        print(f"\nCamera {idx+1}: {image_name}")
        print(f"  Position: [{cam_pos[0,0]:.2f}, {cam_pos[1,0]:.2f}, {cam_pos[2,0]:.2f}] mm")
        print(f"  Distance from origin: {np.linalg.norm(cam_pos):.2f} mm")
    print("\n" + "="*60)
    
    plt.show()

if __name__ == "__main__":
    import sys
    
    extrinsics_file = sys.argv[1] if len(sys.argv) > 1 else 'extrinsics.yml'
    calibration_file = sys.argv[2] if len(sys.argv) > 2 else 'calibration.yml'
    
    print(f"Loading extrinsics from: {extrinsics_file}")
    print(f"Loading calibration from: {calibration_file}")
    
    visualize_camera_poses(extrinsics_file, calibration_file)
