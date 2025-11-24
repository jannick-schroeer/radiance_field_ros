# Radiance Fields for Robotic Teleoperation

[Project Page](https://rffr.leggedrobotics.com/works/teleoperation/)

## Introduction

This package combines NerfStudio with ROS2 to provide a multi-camera system for data collection and visualization. This includes a ROS2 node for NerfStudio training, helper scripts to interface with the NerfStudio CLI, as well as an RViz2 plugin for visualization.

**Note:** This package has been migrated from ROS1 Noetic to ROS2 Jazzy.

## Installation

### System Prerequisites

- ROS2 Jazzy (Ubuntu 24.04)
- CUDA-capable GPU (recommended)
- Python 3.10+

### ROS2 Dependencies

Start by cloning this repository into your ROS2 workspace and using [rosdep](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/Rosdep.html) to install system packages:

```bash
cd ~/ros2_ws/src
git clone https://github.com/leggedrobotics/radiance_field_ros.git
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
```

Install additional ROS2 packages:

```bash
sudo apt install ros-jazzy-cv-bridge ros-jazzy-image-transport \
    ros-jazzy-tf2-ros ros-jazzy-message-filters \
    ros-jazzy-rviz2 ros-jazzy-rviz-common ros-jazzy-rviz-rendering \
    ros-jazzy-rviz-default-plugins ros-jazzy-rclcpp-action
```

### NerfStudio Installation

Next you need to link this package to NerfStudio. If NerfStudio is already installed and in a conda environment, activate that first then go into this folder and run `pip install -e .`.

If NerfStudio is not already installed, you can install it with the following commands:

```bash
# Create and activate conda environment
conda create --name nerfstudio_ros -y python=3.12.3
conda activate nerfstudio_ros
python -m pip install --upgrade pip

# Install PyTorch with CUDA 11.8 support
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit

# This may take a while to build
pip install ninja
python -m pip install --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"

pip install nerfstudio==1.1.3

# Install ROS2-specific Python packages
pip install transforms3d ros2_numpy

# Finally install the package and NerfStudio with
cd ~/ros2_ws/src/radiance_field_ros
pip install -e .
```

### Building the ROS2 Workspace

Build the package as normal with `colcon build`:

```bash
cd ~/ros2_ws
colcon build --symlink-install --packages-select nerf_teleoperation_msgs nerf_view_controller nerf_teleoperation
source install/setup.bash
```

### Verification

Double check installation worked with:

```bash
ns-ros -h
```

This should display the help message along with all the installed NerfStudio methods. 

Also verify that the RViz2 plugin works by launching RViz2 with the workspace sourced and switching to the `NerfViewController` type in the Views panel:

```bash
rviz2
```


## Usage
### Configuration

Both the online and offline modes are setup using the configuration files located in the config/ folder. Their parameters and layout are as follows:
```yaml
---
# Base config for the NerfStudio ROS sensors

height: int  # image height
width: int   # image width
fx: float    # focal length in pixels [optional]
fy: float    # focal length in pixels [optional]
cx: float    # principal point in pixels [optional]
cy: float    # principal point in pixels [optional]
k1: float    # radial distortion coefficient [optional]
k2: float    # radial distortion coefficient [optional]
k3: float    # radial distortion coefficient [optional]
p1: float    # tangential distortion coefficient [optional]
p2: float    # tangential distortion coefficient [optional]
base_frame: string   # root frame for the camera system, should be fixed such as "world" or "map"
use_preset_D: bool   # whether to force the preset distortion parameters [optional]
num_images: int      # number of images to capture
num_start: int       # number of images to capture before training starts, defaults to all images [optional]
hz: int              # capture rate in hz
blur_threshold: int  # threshold for blur detection between 0 and 100
publish_hz: int      # rate to publish the a splat pointcloud2 at [optional]
cameras:             # array of cameras to subscribe too
	- name: string         # name of the camera
		image_topic: string  # topic for the rgb image
		depth_topic: string  # topic for the depth image [optional]
		info_topic:  string  # topic for the camera info
		camera_frame: string # frame of the camera

```

### Offline Training

```bash
ns-ros-save --config_path <config_file> --save_path <output_folder> --no-run-on-start [OPTIONS]
```

To just capture data in the NerfStudio format for later use with a non-ROS NerfStudio install, run the `ns-ros-save` command. This will start the ROS2 node, and save the data into an `rgb/`, and `depth/` folder if applicable. Various `[OPTIONS]` arguments may also be specified to overwrite any of the components in the config file shown above. For example `--base-frame odom` or `--num_start 5` to overwrite the parameters from the config. 

The program will automatically save the data once the preset number of images is reached, or the service is triggered with:

```bash
ros2 service call /save_transforms std_srvs/srv/Empty
```

Or the program is terminated with `ctrl-c`. The capturing can be paused and resumed using:

```bash
ros2 service call /toggle std_srvs/srv/Empty
```


### Online Training

```bash
ns-ros <model-name> --config_path <config_file> [OPTIONS]
```

To train a model with the ROS2 node, run the `ns-ros` command with some `<model-name>`. Any model installed and working with `ns-train` should work with the ROS2 node. The `<config_file>` specifies the path to sensor config detailing all the ROS2 topics to subscribe to and node parameters. Various `[OPTIONS]` arguments may also be specified to overwrite any of the components in the config file shown above. For example `--base-frame odom` or `--num_start 5` to overwrite the parameters from the config. 

This will start the ROS2 node, and wait for data to start streaming. It will then begin training the model based on the config file and allow visualization from the NerfStudio viewer, or interaction via the action server. 

The data capture can be paused and resumed using:

```bash
ros2 service call /set_capture std_srvs/srv/SetBool "{data: false}"  # Pause
ros2 service call /set_capture std_srvs/srv/SetBool "{data: true}"   # Resume
```

For splat reconstruction, the following command will save the `splat.ply` file to the output folder:

```bash
ros2 service call /save_splat std_srvs/srv/Empty
```


### Visualization

With the workspace sourced, the RViz2 plugin should be linked, allowing you to select `NerfViewController` from the Type dropdown in the Views panel. This will send render requests to the NerfStudio node, and display the renders in the RViz2 window.

For more immersive rendering, checkout the Unity VR project at [nerf-teleoperation-unity](https://github.com/leggedrobotics/unity_ros_teleoperation).

### Datasets

Some sample ROS bag datasets can be found [here](https://drive.google.com/drive/folders/1_Z-Z5WJOUWyvzGk0lrY_ORTcB7Wi2xQw?usp=sharing) along with information about which config file goes with each bag.

**Note:** The sample bags are in ROS1 format. You'll need to convert them to ROS2 using [rosbags](https://gitlab.com/ternaris/rosbags):

```bash
pip install rosbags
rosbags-convert your_bag.bag --dst your_bag_ros2
```

## Troubleshooting

### Conda Environment Issues

If there is an issue with the conda environment and the ROS2 workspace, you can make colcon use the conda environment for the Python path by cleaning and rebuilding the workspace with the conda environment activated:

```bash
conda activate nerfstudio
cd ~/ros2_ws
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

### Import Errors

If you encounter import errors for `ros2_numpy` or `transforms3d`, make sure they are installed in your conda environment:

```bash
conda activate nerfstudio
pip install ros2_numpy transforms3d
```

### RViz2 Plugin Not Found

If the RViz2 plugin doesn't appear in the Views panel, ensure that:
1. The workspace is properly sourced: `source ~/ros2_ws/install/setup.bash`
2. The plugin was built successfully: Check the colcon build output for `nerf_view_controller`
3. The plugin description file is properly installed

### TF2 Lookup Errors

If you get TF2 transform lookup errors, ensure:
1. Your transforms are being published
2. The `base_frame` in your config matches the actual frame in your TF tree
3. Use `ros2 run tf2_ros tf2_echo <source_frame> <target_frame>` to debug

## Migration from ROS1 to ROS2

This package has been migrated from ROS1 Noetic to ROS2 Jazzy. Key changes include:

### Python Changes
- `rospy` → `rclpy`
- `ros_numpy` → `ros2_numpy`
- `tf.transformations` → `transforms3d`
- Node initialization now requires inheriting from `rclpy.node.Node`
- Service/action callbacks have different signatures

### Build System Changes
- `catkin_make`/`catkin build` → `colcon build`
- `package.xml` format 2/3 (ament_cmake)
- `CMakeLists.txt` uses ament_cmake macros
- Python packages use setuptools instead of catkin_python

### ROS API Changes
- `rosservice call` → `ros2 service call`
- `rostopic echo` → `ros2 topic echo`
- `rosbag` → `ros2 bag`
- Action servers use `rclcpp_action` instead of `actionlib`
- Message field names changed (e.g., `CameraInfo.K` → `CameraInfo.k`)

### RViz Plugin Changes
- `rviz` → `rviz2`
- RViz plugin API completely redesigned
- Uses `rviz_common`, `rviz_rendering`, `rviz_default_plugins`

For more details on ROS2 migration, see the [official ROS2 migration guide](https://docs.ros.org/en/jazzy/The-ROS2-Project/Contributing/Migration-Guide.html).

## Citing
If you use this project in your work please cite [this paper](https://arxiv.org/abs/2407.20194):
```text
@misc{wildersmith2025radiancefieldsroboticteleoperation,
      title={Radiance Fields for Robotic Teleoperation}, 
      author={Maximum Wilder-Smith and Vaishakh Patil and Marco Hutter},
      year={2024},
      eprint={2407.20194},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2407.20194}, 
}
```
