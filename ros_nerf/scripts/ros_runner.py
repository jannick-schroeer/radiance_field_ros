#!/usr/bin/env python3
"""
ros_runner.py

This main script to run the ROS2 node for training a NerfStudio model online.
Runs with ns-ros <method> <config> to start the node.
"""

import functools
import logging
import random
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import OrderedDict
import os

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.qos import QoSProfile
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.time import Time
from rclpy.logging import LoggingSeverity
from rclpy.callback_groups import ReentrantCallbackGroup
from tf2_ros import Buffer, TransformListener
import torch
import tyro
from ros2_numpy import numpify, msgify
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.scripts.exporter import ExportGaussianSplat
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
from nerfstudio.data.datamanagers.full_images_datamanager import \
    FullImageDatamanager
from nerfstudio.data.datamanagers.parallel_datamanager import \
    ParallelDataManager
from nerfstudio.configs.method_configs import all_methods, all_descriptions
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.engine.callbacks import (TrainingCallback,
                                         TrainingCallbackLocation)
from nerfstudio.utils import profiler
from nerfstudio.utils.rich_utils import CONSOLE

from rich.logging import RichHandler
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TextColumn,
                           TimeRemainingColumn)

from sensor_msgs.msg import CompressedImage, Image, PointCloud2, PointField
from std_msgs.msg import Float32, UInt16
from std_srvs.srv import Empty, SetBool
from typing_extensions import Annotated

try:
    from nerf_teleoperation_msgs.action import NerfRenderRequest
    from nerf_teleoperation_msgs.action._nerf_render_request import (
        NerfRenderRequest_Feedback as Feedback,
        NerfRenderRequest_Goal as Goal,
        NerfRenderRequest_Result as Result
    )
except ImportError as e:
    print("Failed to import nerf_teleoperation, did you source the colcon workspace?")
    sys.exit(1)

import threading

from ros_nerf.data.ros_dataloader import ROSDataloader, ROSEvalDataLoader
from ros_nerf.data.ros_dataparser import ROSDataParserConfig
from ros_nerf.data.ros_dataset import ROSDataset
from ros_nerf.utils.ros_config import ROSConfig

NerfstudioConfig = tyro.conf.SuppressFixed[
    tyro.conf.FlagConversionOff[
        tyro.extras.subcommand_type_from_defaults(defaults=all_methods, descriptions=all_descriptions, prefix_names=False)
    ]
]


class Modes(Enum):
    """Modes for rendering output."""

    DYNAMIC = 0
    """Dynamic mode, where the data is rendered only on request."""

    CONTINUOUS = 1
    """Continuous mode, where the data is streamed continuously."""

    FOVEATED = 2
    """WIP _Foveated mode, where the data is streamed continuously._"""

    VR = 3
    """Renders equirectangular images for VR streaming."""


@dataclass
class RunnerConfig:
    """Configuration for running the ROS2 node with NerfStudio parameters."""

    nerf: NerfstudioConfig
    ros: Annotated[ROSConfig, tyro.conf.arg(name='')]


class RosRunner(Node):
    """Class to maintain the ROS2 node and system."""

    def __init__(self, runner_config: RunnerConfig):
        super().__init__("nerf_studio_server")
        self.render_resolutions = (0.4, 1.0)
        self._feedback = Feedback()
        self._result = Result()
        self.training = False
        self.train_lock = Lock()
        self.mode = Modes.DYNAMIC
        self.buffer = Buffer()
        self.tf_listener = TransformListener(self.buffer, self)
        self.callback_group = ReentrantCallbackGroup()

        # Publishers
        self.step_pub = self.create_publisher(UInt16, "nerf_step", 3)
        self.loss_pub = self.create_publisher(Float32, "nerf_loss", 3)

        # Services
        self.create_service(Empty, "save_transforms", self.write_json)
        self.create_service(SetBool, "set_capture", self.set_capture)

        # Action Server
        self._as = ActionServer(
            self,
            NerfRenderRequest,
            "render_nerf",
            execute_callback=self.execute,
            callback_group=self.callback_group,
        )

        self.config = runner_config.nerf
        self.ros_config = runner_config.ros
        self.name = self.ros_config.update()

        datamanager = None
        if hasattr(self.config.pipeline.datamanager._target, "__origin__") or self.config.pipeline.datamanager._target == ParallelDataManager:
            # Currently doesnt support the parallel datamanager so we swap it to a vanilla one

            self.config.pipeline.datamanager._target = VanillaDataManager[ROSDataset]
            datamanager = 'vanilla'
        else:                   
            self.config.pipeline.datamanager._target = FullImageDatamanager[ROSDataset]
            datamanager = 'full'

        self.config.pipeline.datamanager.dataparser = ROSDataParserConfig()

        # Pass the setup ROS config to the dataparser for linking
        self.config.pipeline.datamanager.dataparser.config = self.ros_config

        # Create callback to run every 2 training iterations
        trainer_cb = TrainingCallback(where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                                      func=self.training_cb,
                                      update_every_num_iters=2)

        # Display config settings
        self.ros_config.print_to_terminal()
        self.config.experiment_name = self.name
        self.config.set_timestamp()
        self.config.print_to_terminal()
        self.config.save_config()
        self.get_logger().info(f"Loading config {self.name}")

        # Publish the config to ROS
        # starting with the model name to the parameter server
        self.declare_parameter("model_name", self.config.method_name)
        self.declare_parameter("config_name", self.name)

        # TODO: remove when this is fixed in current nerfstudio
        # for now create the folder if it doesn't exist
        exp_path = Path('outputs') / self.name / self.config.method_name / self.config.timestamp
        exp_path.mkdir(parents=True, exist_ok=True)


        try:
            self.set_seed(self.config.machine.seed)

            # Create trainer using setup factory
            self.trainer = config.setup(local_rank=0, world_size=1)
            self.trainer.setup()
            print("Trainer setup")
            self.train_dataset = self.trainer.pipeline.datamanager.train_dataset
            self.eval_dataset = self.trainer.pipeline.datamanager.eval_dataset


            self.trainer.pipeline.datamanager.setup_train()
            self.trainer.pipeline.datamanager.setup_eval()

            # Handle overwriting for different datamanagers
            # Full datamanager, we are already caching the images in our dataset so we can pass that directly to the trainer
            if datamanager == 'full':
                self.train_dataset.ray_cameras = self.train_dataset.cameras
                self.eval_dataset.ray_cameras = self.eval_dataset.cameras


                self.trainer.pipeline.datamanager.cached_train = self.train_dataset
                self.trainer.pipeline.datamanager.cached_eval = self.eval_dataset

                self.trainer.pipeline.datamanager.train_cameras = self.train_dataset.cameras
                self.trainer.pipeline.datamanager.eval_cameras = self.eval_dataset.cameras

                # self.trainer.pipeline.datamanager.sample_train_cameras = sample_train_cameras

                self.trainer.pipeline.datamanager.sample_train_cameras = self.train_dataset.get_indices
                self.train_dataset.reset_cameras()


            # If we are using the vanilla datamanager, we need to replace the dataloader with our ROS one
            if datamanager == 'vanilla':      
                dataloader = ROSDataloader(
                    dataset=self.train_dataset,
                    device=self.trainer.pipeline.model.device)

                self.trainer.pipeline.datamanager.train_image_dataloader = dataloader
                
                self.trainer.pipeline.datamanager.iter_train_image_dataloader = iter(dataloader)
                self.train_dataset.ray_cameras = self.trainer.pipeline.datamanager.train_ray_generator.cameras

                eval_image_dataloader = ROSDataloader(
                    dataset=self.eval_dataset,
                    device=self.trainer.pipeline.model.device,
                    )               
                
                self.eval_dataset.ray_cameras = self.trainer.pipeline.datamanager.eval_ray_generator.cameras     
                self.trainer.pipeline.datamanager.eval_image_dataloader = eval_image_dataloader
                self.trainer.pipeline.datamanager.iter_eval_image_dataloader = iter(eval_image_dataloader)



            eval_dataloader = ROSEvalDataLoader(
                input_dataset=self.eval_dataset,
                device=self.trainer.pipeline.model.device,
                idx=ros_config.eval_indicies)

            self.trainer.pipeline.datamanager.eval_dataloader = eval_dataloader
            

            # if we are running a splat model, add service call to save the splat
            if "splat" in self.config.method_name:
                self.create_service(Empty, "save_splat", self.write_splat)

                # also check if we are supposed to publish the splat and if so create a publisher
                if self.ros_config.publish_hz > 0:
                    self.get_logger().info(f"Publishing splat at {self.ros_config.publish_hz} Hz to /splat")
                    self.splat_pub = self.create_publisher(PointCloud2, "splat", 1)
                    
                    splat_thread = threading.Thread(target=self.splat_pub_thread)
                    splat_thread.daemon = True
                    splat_thread.start()

                    print("Splat thread started")



            self.base_frame = self.train_dataset.base_frame

            # Register publishing callback
            self.trainer.callbacks.append(trainer_cb)

            # Enter loop for some time waiting for data to be received
            start_time = self.get_clock().now().seconds_nanoseconds()[0]
            timeout_sec = 1_000_000
            num_imgs_start = self.train_dataset.num_start
            status = False
            self.get_logger().info("Waiting for data")
            with Progress(TextColumn("[bold blue]{task.description}"), BarColumn(), TimeRemainingColumn(), MofNCompleteColumn(), TextColumn("Images loaded"), console=CONSOLE) as progress:
                capture_task = progress.add_task("Capturing initial data...", total=num_imgs_start)

                while rclpy.ok() and self.get_clock().now().seconds_nanoseconds()[0] - start_time < timeout_sec:
                    current_num_imgs = self.train_dataset.current_idx
                    progress.update(capture_task, completed=current_num_imgs)
                    if current_num_imgs >= num_imgs_start:
                        status = True
                        break
                    time.sleep(0.05)

            if not status:
                self.get_logger().error("No data received, shutting down")
                self.sigint_handler()
            else:
                self.get_logger().info("Data received, starting training")
                self.training = True

                with Progress(TextColumn("[bold blue]{task.description}"), BarColumn(), TimeRemainingColumn(), MofNCompleteColumn(), TextColumn("Images loaded"), console=CONSOLE) as progress:
                    capture_task = progress.add_task("Capturing data...", total=self.train_dataset.num_images)
                    # Starts the main nerfstudio training loop
                    def start_training():
                        self.trainer.train()

                    # Start training in a separate thread
                    self.training_thread = threading.Thread(target=start_training)
                    self.training_thread.daemon = True
                    self.training_thread.start()
                    while rclpy.ok() and self.training_thread.is_alive():
                        current_num_imgs = self.train_dataset.current_idx
                        progress.update(capture_task, completed=current_num_imgs)
                        if current_num_imgs >= self.train_dataset.num_images:
                            break
                        time.sleep(0.05)

            self.training_thread.join()
            
            self.train_dataset.run = False
            self.eval_dataset.run = False

            self.get_logger().info("Training finished")

        except Exception as e:
            self.get_logger().error(str(e))
            traceback.print_exc()
            self.sigint_handler()
        finally:
            profiler.flush_profiler(self.config.logging)

    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def sigint_handler(self, sig=None, frame=None):
        """Handle SIGINT signal for graceful shutdown."""
        self.get_logger().info("Shutting down...")
        if hasattr(self, 'trainer'):
            self.trainer.save_checkpoint()
        rclpy.shutdown()
        sys.exit(0)

    def training_cb(self, step: int) -> None:
        """Callback to run before each training iteration."""

        # Publish training step
        step_msg = UInt16()
        step_msg.data = step
        self.step_pub.publish(step_msg)

        # Publish training loss
        loss_msg = Float32()
        # with torch.no_grad():
        with torch.autocast(device_type='cpu'):

            # Get loss dict from the model
            _, loss_dict, metrics_dict = self.trainer.pipeline.get_train_loss_dict(
                step=step)

            # Sum all losses
            loss = functools.reduce(
                torch.add, loss_dict.values()).detach().cpu().numpy()

            # Unstable training, such as with incorrect intrinsics, can cause NaN loss and an all black render
            if np.isnan(loss):
                self.get_logger().error("Loss is nan!!")
                loss = 0
                # self.sigint_handler()

            loss_msg.data = loss
            self.loss_pub.publish(loss_msg)

    def execute(self, goal_handle):
        """Callback for ROS2 action server."""
        goal = goal_handle.request
        self.get_logger().info("Received render goal")

        # Check that training has started and is not paused
        if self.training and (self.trainer.training_state == "training" or self.trainer.training_state == "completed"):

            stime = time.time()

            # Convert the camera pose to transform matrix
            pose_msg = goal.pose
            pose = numpify(pose_msg)

            # Get the transform from the base frame to the camera frame
            try:
                tf = self.buffer.lookup_transform(
                    self.base_frame, goal.frame_id, Time(seconds=0))
                tf = numpify(tf.transform)
            except Exception as e:
                self.get_logger().error(f"Failed to get transform: {e}")
                goal_handle.abort()
                return self._result

            base_pose = tf@pose

            # Create a compressed image message for sending render
            compressed_msg = CompressedImage()
            compressed_msg.format = "jpeg"

            client_id = goal.client_id

            # Convert the pose to a tensor for NerfStudio
            c2w = torch.tensor(base_pose[:3, :])
            c2w = c2w.to(dtype=torch.float32)

            dtime = time.time() - stime
            self.get_logger().debug(f"Time to get pose: {dtime}")

            img_ = np.zeros((goal.height, goal.width, 4), dtype=np.uint8)
            self.mode = Modes(goal.mode)

            # Get training lock to prevent too many resources being used, TODO: verify with threaded setup
            with self.trainer.train_lock:

                stime = time.time()

                # Set the render bounding box if included in the goal
                if goal.box_size > 0:
                    self.get_logger().info("Cropping to box size: %s" % goal.box_size)

                    crop_min = torch.tensor(
                        [-1000, -1000, -goal.box_size], dtype=torch.float32)
                    crop_max = torch.tensor(
                        [1000, 1000, goal.box_size], dtype=torch.float32)

                    # Either update or create the render bounding box
                    if isinstance(self.trainer.pipeline.model.render_aabb, SceneBox):
                        self.trainer.pipeline.model.render_aabb.aabb[0] = crop_min
                        self.trainer.pipeline.model.render_aabb.aabb[1] = crop_max
                    else:
                        self.trainer.pipeline.model.render_aabb = SceneBox(
                            aabb=torch.stack([crop_min, crop_max], dim=0))
                else:
                    self.trainer.pipeline.model.render_aabb = None

                # Begin rendering at each resolution
                for i, res in enumerate(self.render_resolutions):
                    t = time.time()

                    res *= goal.resolution

                    # Scaling for foveated rendering
                    if self.mode == Modes.FOVEATED:
                        scale = 1 - (i/len(self.render_resolutions))
                    else:
                        scale = 1

                    height = int(goal.height*res*scale)
                    width = int(goal.width*res*scale)

                    self.get_logger().info(f"Render at {width}x{height}, scale {scale} res {res}")

                    # Setup the cameras for rendering based on perspective or VR rendering mode
                    fl = (height/2) / goal.fov_factor
                    if self.mode == Modes.VR:  # equirectangular
                        pph = height / 2
                        ppw = height
                        fx = float(ppw)
                        cx = fx
                        fy = float(pph)
                        cy = fy
                        fy *= 2
                        camType = CameraType.EQUIRECTANGULAR
                        w = int(ppw*2)
                        h = int(pph*2)
                    else:
                        pph = height
                        ppw = width
                        fx = fl
                        cx = ppw / 2
                        fy = fl
                        cy = pph / 2
                        camType = CameraType.PERSPECTIVE
                        w = int(ppw)
                        h = int(pph)

                    camera = Cameras(fx=fx,
                                     fy=fy,
                                     cx=cx,
                                     cy=cy,
                                     width=w,
                                     height=h,
                                     camera_type=camType,
                                     camera_to_worlds=c2w[None, ...],
                                     times=torch.tensor([0.0]),)

                    # Set the camera to eval mode and move to GPU
                    camera = camera.to(
                        device=self.trainer.pipeline.model.device)
                    self.trainer.pipeline.model.eval()

                    # Generate the camera ray bundle and render the image
                    with torch.no_grad():
                        # if self.name == "splatfacto":
                            # camera_ray_bundle = camera
                        # else:
                            # camera_ray_bundle = camera.generate_rays(
                                # camera_indices=0, aabb_box=self.trainer.pipeline.model.render_aabb)

                        outputs = self.trainer.pipeline.model.get_outputs_for_camera(
                            camera)

                        etime = time.time()
                        self.get_logger().info(f"Rendered in {etime - t} at {res}%")

                        try:
                            # Some models don't have depth, or its named differently, but prefer expected_depth
                            try: 
                                depth_img_ = outputs['expected_depth'].cpu().numpy()
                            except KeyError:
                                depth_img_ = outputs['depth'].cpu().numpy()

                            depth_img_ = cv2.resize(depth_img_, (goal.width, goal.height), interpolation=cv2.INTER_NEAREST)

                        except Exception as e:
                            self.get_logger().error(outputs.keys())
                            self.get_logger().error(str(e))

                        if self.mode == Modes.FOVEATED:
                            # For foveated rendering, we need to scale the image and place it in the center of the output

                            tmp = cv2.resize(outputs['rgb'].cpu().numpy()[..., ::-1]*255, (int(
                                goal.width*scale), int(goal.height*scale)), interpolation=cv2.INTER_NEAREST)
                            img_[int(img_.shape[0]*(1-scale))//2:int(img_.shape[0]*(1-scale))//2+tmp.shape[0], int(
                                img_.shape[1]*(1-scale))//2:int(img_.shape[1]*(1-scale))//2+tmp.shape[1], :3] = tmp
                        else:
                            # Otherwise, just resize the image to the output resolution
                            img_[:, :, :3] = cv2.resize(outputs['rgb'].cpu().numpy(
                            )[..., ::-1]*255, (goal.width, goal.height), interpolation=cv2.INTER_NEAREST)

                        self.get_logger().info(f"min max depth {np.min(depth_img_)}  {np.max(depth_img_)}")

                        # Scale the depth image to 0-1 for better support outside of ROS
                        depth_img_ = 1 / (depth_img_ + 1)

                        self._feedback.resolution = res
                        self._feedback.client_id = client_id

                        compressed_msg.data = cv2.imencode('.jpg', img_)[
                            1].tostring()

                        # Send feeback at the lower resolutions
                        self._feedback.rgb_image = compressed_msg
                        self._feedback.depth_image = msgify(
                            Image, depth_img_, encoding="32FC1")
                        goal_handle.publish_feedback(self._feedback)

                        CONSOLE.print(
                            f"Published feedback in {time.time() - etime}", style="bold green")

                    # Resume training
                    self.trainer.pipeline.model.train()

                    if goal_handle.is_cancel_requested:
                        goal_handle.canceled()
                        self.get_logger().info("Render canceled")
                        return self._result

                self.get_logger().debug(f"Rendered in {time.time() - stime}")
        else:
            goal_handle.abort()
            self.get_logger().info("Render not possible, no training data")
            return self._result

        # If we are in continuous mode, keep rendering until preempted
        if self.mode == Modes.CONTINUOUS:
            with torch.no_grad():
                while rclpy.ok() and goal_handle.is_active:

                    try:
                        tf = self.buffer.lookup_transform(
                            self.base_frame, goal.frame_id, Time(seconds=0))
                        tf = numpify(tf.transform)
                    except Exception as e:
                        self.get_logger().error(f"Failed to get transform: {e}")
                        break

                    base_pose = tf@pose

                    camera.camera_to_worlds[0] = torch.tensor(base_pose[:3, :])
                    camera_ray_bundle = camera.generate_rays(
                        camera_indices=0, aabb_box=self.trainer.pipeline.model.render_aabb)
                    outputs = self.trainer.pipeline.model.get_outputs_for_camera_ray_bundle(
                        camera_ray_bundle)


                    try: 
                        depth_img_ = outputs['expected_depth'].cpu().numpy()
                    except KeyError:
                        depth_img_ = outputs['depth'].cpu().numpy()

                    depth_img_ = cv2.resize(
                        depth_img_, (goal.width, goal.height), interpolation=cv2.INTER_NEAREST)

                    img_ = np.zeros(
                        (goal.height, goal.width, 4), dtype=np.uint8)

                    img_[:, :, :3] = cv2.resize(outputs['rgb'].cpu().numpy(
                    )[..., ::-1]*255, (goal.width, goal.height), interpolation=cv2.INTER_NEAREST)
                    img_[:, :, 3] = (np.inf == depth_img_)*250

                    depth_img_[depth_img_ > 10000] = -1

                    self.get_logger().info(f"min max depth {np.min(depth_img_)}  {np.max(depth_img_)}, state {self._as.is_active()}, preempt {self._as.is_preempt_requested()} new goal {self._as.is_new_goal_available()}")

                    depth_img_ = 1 / (depth_img_ + 1)
                    self._feedback.client_id = client_id

                    self._feedback.resolution = res
                    compressed_msg.data = cv2.imencode('.jpg', img_)[
                        1].tostring()

                    # Publish the continuous feedback
                    self._feedback.rgb_image = compressed_msg
                    self._feedback.depth_image = msgify(
                        Image, depth_img_, encoding="32FC1")
                    goal_handle.publish_feedback(self._feedback)

            goal_handle.abort()
            self.get_logger().info("Render preempted")
            return self._result

        compressed_msg.data = cv2.imencode('.jpg', img_)[1].tostring()

        # Publish the final result
        self._result.rgb_image = compressed_msg
        self._result.depth_image = msgify(
            Image, depth_img_, encoding="32FC1")
        self._result.client_id = client_id
        self._result.render_time = time.time()-t
        self._result.resolution = res

        goal_handle.succeed()
        return self._result

    def set_capture(self, request, response):
        """Sets the capture state of the dataset."""
        if not self.train_dataset:
            self.get_logger().error("No train dataset found")
            return SetBool.Response(success=False)

        self.train_dataset.run = request.data
        self.eval_dataset.run = request.data
        self.get_logger().info(f"Capturing set to {request.data}")
        return SetBool.Response(success=True)

    def write_json(self, request, response):
        """Writes the current train dataset to files."""
        if not self.train_dataset:
            self.get_logger().error("No train dataset found")
            return Empty.Response()

        self.train_dataset.save(Path('data') / self.name / self.config.timestamp)
        self.get_logger().info("Saved train dataset")
        return Empty.Response()

    def write_splat(self, request, response):
        """Writes the current splat to a file"""

        if not self.train_dataset:
            self.get_logger().error("No train dataset found")
            return response

        model = self.trainer.pipeline.model

        filename = Path('outputs') / self.name / self.config.timestamp / "splat.ply"

        os.makedirs(filename.parent, exist_ok=True)

        count = 0
        map_to_tensors = OrderedDict()

        with torch.no_grad():
            positions = model.means.cpu().numpy()
            count = positions.shape[0]
            n = count
            map_to_tensors["x"] = positions[:, 0]
            map_to_tensors["y"] = positions[:, 1]
            map_to_tensors["z"] = positions[:, 2]
            map_to_tensors["nx"] = np.zeros(n, dtype=np.float32)
            map_to_tensors["ny"] = np.zeros(n, dtype=np.float32)
            map_to_tensors["nz"] = np.zeros(n, dtype=np.float32)

            if model.config.sh_degree > 0:
                shs_0 = model.shs_0.contiguous().cpu().numpy()
                for i in range(shs_0.shape[1]):
                    map_to_tensors[f"f_dc_{i}"] = shs_0[:, i, None]

                # transpose(1, 2) was needed to match the sh order in Inria version
                shs_rest = model.shs_rest.transpose(1, 2).contiguous().cpu().numpy()
                shs_rest = shs_rest.reshape((n, -1))
                for i in range(shs_rest.shape[-1]):
                    map_to_tensors[f"f_rest_{i}"] = shs_rest[:, i, None]
            else:
                colors = torch.clamp(model.colors.clone(), 0.0, 1.0).data.cpu().numpy()
                map_to_tensors["colors"] = (colors * 255).astype(np.uint8)

            map_to_tensors["opacity"] = model.opacities.data.cpu().numpy()

            scales = model.scales.data.cpu().numpy()
            for i in range(3):
                map_to_tensors[f"scale_{i}"] = scales[:, i, None]

            quats = model.quats.data.cpu().numpy()
            for i in range(4):
                map_to_tensors[f"rot_{i}"] = quats[:, i, None]


        # post optimization, it is possible have NaN/Inf values in some attributes
        # to ensure the exported ply file has finite values, we enforce finite filters.
        select = np.ones(n, dtype=bool)
        for k, t in map_to_tensors.items():
            n_before = np.sum(select)
            select = np.logical_and(select, np.isfinite(t).all(axis=-1))
            n_after = np.sum(select)
            if n_after < n_before:
                CONSOLE.print(f"{n_before - n_after} NaN/Inf elements in {k}")

        if np.sum(select) < n:
            CONSOLE.print(f"values have NaN/Inf in map_to_tensors, only export {np.sum(select)}/{n}")
            for k, t in map_to_tensors.items():
                map_to_tensors[k] = map_to_tensors[k][select]
            count = np.sum(select)

        ExportGaussianSplat.write_ply(str(filename), count, map_to_tensors)
        
        CONSOLE.print(f"Saved splat to {filename}")
        
        return response
    
    def publish_splat(self):
        # Publishing the splat as a PointCloud2 message
        # Fields:
        # 0 - x: mean x position of the splat
        # 1 - y: mean y position of the splat
        # 2 - z: mean z position of the splat
        # 3 - rgb8: color of the splat in a packed uint32
        # 4 - scale_0: scale of the splat in x direction
        # 5 - scale_1: scale of the splat in y direction
        # 6 - scale_2: scale of the splat in z direction
        # 7 - rot_0: quaternion x component
        # 8 - rot_1: quaternion y component
        # 9 - rot_2: quaternion z component
        # 10 - rot_3: quaternion w component
        # 11 - nx: normal x component
        # 12 - ny: normal y component
        # 13 - nz: normal z component
        # 14 - f_dc_0: diffuse color 0
        # 15 - f_dc_1: diffuse color 1
        # 16 - f_dc_2: diffuse color 2
        # 17 - opacity: opacity of the splat


        splat = PointCloud2()
        splat.header.stamp = self.get_clock().now().to_msg()
        splat.header.frame_id = self.base_frame
        splat.height = 1

        try:
            with torch.no_grad():
                model = self.trainer.pipeline.model

                positions = model.means.cpu().numpy().astype(np.float32)
                normals = np.zeros_like(positions, dtype=np.float32)
                colors = model.shs_0.contiguous().cpu().numpy().astype(np.float32)
                opacities = model.opacities.data.cpu().numpy().astype(np.float32)
                scales = model.scales.data.cpu().numpy().astype(np.float32)
                quats = model.quats.data.cpu().numpy().astype(np.float32)
                rgb = model.colors.clone().cpu().numpy().astype(np.float32)

                count = positions.shape[0]
                splat.width = count

                splat.fields = [
                    PointField('x', 0, PointField.FLOAT32, 1),
                    PointField('y', 4, PointField.FLOAT32, 1),
                    PointField('z', 8, PointField.FLOAT32, 1),
                    PointField('rgb', 12, PointField.UINT32, 1),
                    PointField('scale_0', 16, PointField.FLOAT32, 1),
                    PointField('scale_1', 20, PointField.FLOAT32, 1),
                    PointField('scale_2', 24, PointField.FLOAT32, 1),
                    PointField('rot_0', 28, PointField.FLOAT32, 1),
                    PointField('rot_1', 32, PointField.FLOAT32, 1),
                    PointField('rot_2', 36, PointField.FLOAT32, 1),
                    PointField('rot_3', 40, PointField.FLOAT32, 1),
                    PointField('nx', 44, PointField.FLOAT32, 1),
                    PointField('ny', 48, PointField.FLOAT32, 1),
                    PointField('nz', 52, PointField.FLOAT32, 1),
                    PointField('f_dc_0', 56, PointField.FLOAT32, 1),
                    PointField('f_dc_1', 60, PointField.FLOAT32, 1),
                    PointField('f_dc_2', 64, PointField.FLOAT32, 1),
                    PointField('opacity', 68, PointField.FLOAT32, 1)
                ]

                splat.point_step = 72
                splat.row_step = splat.point_step * count
                splat.is_dense = True
                splat.is_bigendian = False

                rgb = rgb[..., ::-1]  # BGR to RGB
                rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                a = (opacities * 255).astype(np.uint8)

                rgb = np.hstack([rgb, a]).view(np.float32)

                data = np.hstack([positions, rgb, normals, colors, opacities, scales, quats])
                splat.data = data.tobytes()

                self.splat_pub.publish(splat)

                self.get_logger().debug(f"Published splat with {count} points")
        except Exception as e:
            self.get_logger().error(str(e))

    def splat_pub_thread(self):
        rate = self.create_rate(self.ros_config.publish_hz)
        while rclpy.ok():
            if self.training:
                self.publish_splat()
                rate.sleep()
                

def main(args=None):
    """Entrypoint for running the ROS2 node and system directly from CLI."""
    rclpy.init(args=args)
    tyro.extras.set_accent_color("#367ac6")
    runner_config = tyro.cli(RunnerConfig)
    ros_runner = RosRunner(runner_config)

    executor = MultiThreadedExecutor()
    executor.add_node(ros_runner)

    try:
        executor.spin()
    except KeyboardInterrupt:
        ros_runner.get_logger().info("Keyboard interrupt, shutting down.\n")
    finally:
        ros_runner.sigint_handler()
        ros_runner.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
