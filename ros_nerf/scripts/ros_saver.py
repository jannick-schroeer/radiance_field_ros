#!/usr/bin/env python3
"""
ros_saver.py

This script runs a special node that saves the images and camera poses to data/ in conventional nerfstudio format.
This includes RGB/ and Depth/ (if applicable) folders for images, and a transforms.json file.
Running ns-train from this folder will train on the data using standard nerfstudio training.
"""

import json
import yaml
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from collections import namedtuple

import numpy as np
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
import torch
import tyro
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nerfstudio.utils.rich_utils import CONSOLE
from rich import box
from rich.align import Align
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TextColumn,
                           TimeRemainingColumn)
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_srvs.srv import Empty
from typing_extensions import Annotated

from ros_nerf.utils.sensor import Sensor, type_to_ns, tf_to_transform
from ros_nerf.utils.ros_config import ROSConfig

@dataclass
class SaverConfig:
    """Configuration for the ROS saver node."""

    save_path: Path = Path.cwd() / "data"
    """Path to save the data to. Defaults to data/ in the current working directory."""

    ros: Annotated[ROSConfig, tyro.conf.arg(name="")] = ROSConfig()
    """ROS configuration settings"""


class ROSSaver(Node):
    """Class to create a ROS node that saves images and poses for nerfstudio training."""

    def __init__(self, config: SaverConfig):
        """Creates the ROS node to save"""

        super().__init__("ros_saver")
        signal.signal(signal.SIGINT, self.shutdown)
        
        self.get_logger().info("ROS Saver node started")

        self.create_service(Empty, "save_transforms", self.write_json)
        self.create_service(Empty, "toggle", self.toggle)

        # Transforms holds the data that will go into transforms.json
        # Currently only supports perspective camera model
        self.transforms = {
            "camera_model": "OPENCV",
            "frames": []
            }
        
        self.config = config.ros
        name = self.config.update()

        # Check if we are dealing with multiple cameras/intrinsic parameters or just one
        self.multi_cam = len(self.config.cameras) > 1

        if not self.multi_cam:
            # Try to populate the transforms dict with the config file, if multiple cameras only store this per frame
            self.transforms.update({
                "w": self.config.width,
                "h": self.config.height,
                "fl_x": getattr(self.config, "fx", 0),
                "fl_y": getattr(self.config, "fy", 0),
                "cx": getattr(self.config, "cx", 0),
                "cy": getattr(self.config, "cy", 0),
                "k1": getattr(self.config, "k1", 0),
                "k2": getattr(self.config, "k2", 0),
                "p1": getattr(self.config, "p1", 0),
                "p2": getattr(self.config, "p2", 0)
            })

        # for naming compatibility with normal ros mode
        self.cameras = [
            namedtuple('Camera', ['height', 'width', 'fx', 'fy', 'cx', 'cy', 'camera_type', 'distortion_params'])(
            **{
                'height': self.config.height,
                'width': self.config.width,
                'fx': getattr(self.config, "fx", 0),
                'fy': getattr(self.config, "fy", 0),
                'cx': getattr(self.config, "cx", 0),
                'cy': getattr(self.config, "cy", 0),
                'camera_type': type_to_ns('plumb_bob'),
                'distortion_params': torch.tensor([getattr(self.config, "k1", 0), getattr(self.config, "k2", 0), getattr(self.config, "p1", 0), getattr(self.config, "p2", 0), 0])
            })
        ]

        self.max_imgs = self.config.num_images
        self.run = self.config.run_on_start

        self.depth = any(['depth_topic' in sensor for sensor in self.config.cameras])

        self.rgb_start = -1
        if self.depth:
            rospy.loginfo("Capturing depth data")
            self.depth_start = -1

        self.current_idx = 0

        self.output_path = config.save_path / time.strftime("%Y-%m-%d_%H-%M-%S")
        self.make_dirs()

        # Create cameras from config file
        self.sensors = [Sensor(**s, **self.config.__dict__) for s in self.config.cameras]

        self.buffer = Buffer()
        self.tf_listener = TransformListener(self.buffer, self)

        for sensor in self.sensors:
            sensor.dataset = self

            msg_type = Image if not sensor.img_topic.endswith("compressed") else CompressedImage

            rgb_sub = Subscriber(sensor.img_topic, msg_type)

            if sensor.depth_topic:
                depth_sub = Subscriber(sensor.depth_topic, Image)
                ts = ApproximateTimeSynchronizer([rgb_sub, depth_sub], 1, 0.1)
                ts.registerCallback(sensor.save_to_file_synced)
                self.get_logger().info(f"Subscribed to {sensor.img_topic} and {sensor.depth_topic}")
            else:
                rgb_sub.registerCallback(sensor.save_img_to_file)
                self.get_logger().info(f"Subscribed to {sensor.img_topic} to RGB topic")
            
            if sensor.info_topic:
                self.create_subscription(CameraInfo, sensor.info_topic, sensor.info_cb, 10)
            else:
                sensor.use_preset_D = True
                sensor.info_cb()
                self.get_logger().info(f"No camera info topic for {sensor.img_topic}, using default values")
                

        # Wait for some data to come in and update one of the sensors
        with CONSOLE.status("[bold green] Waiting for data..."):
            while rclpy.ok() and not any([sensor.updated for sensor in self.sensors]):
                rclpy.spin_once(self, timeout_sec=0.1)

        # Display the progress of loading in new data
        with Progress(TextColumn("[bold blue]{task.description}"), BarColumn(), TimeRemainingColumn(), MofNCompleteColumn(),TextColumn("Images loaded"), console=CONSOLE) as progress:
            capture_task = progress.add_task("Capturing data...", total=self.max_imgs)
            while rclpy.ok():
            
                progress.update(capture_task, completed=len(self.transforms["frames"]), description="Capturing data..." if self.run else "Paused")
                if len(self.transforms["frames"]) >= self.max_imgs:
                    self.get_logger().info("Reached max number of images")
                    self.shutdown()                    
                rclpy.spin_once(self, timeout_sec=0.1)


    def shutdown(self, sig=None, frame=None):
        """Shutdown handler"""
        self.get_logger().info("Shutting down ROS Saver node...")
        self.write_json(None, None)

        # Display the command to train on the data using ns-train and nerfacto
        relative_path = Path(os.path.relpath(self.output_path, Path.cwd()))
        panel_content = Panel(Align(f"ns-train {'depth-' if self.depth else ''}nerfacto nerfstudio-data --orientation-method none --data {relative_path}", "center"), title="Training Command", box=box.ROUNDED, border_style="bold", padding=(1,2))
        CONSOLE.print(panel_content)

        rclpy.shutdown()
        sys.exit(0)


    def write_json(self, request, response):
        """Writes the transforms to a json file"""
        self.get_logger().info(f"Writing transforms {' with' if self.depth else ' without'} depth")
        self.run = False

        with open(f'{self.output_path}/transforms.json','w') as f:
            out = self.transforms
            f.write(json.dumps(out,indent=4))
        
        self.get_logger().info(f"Saved to {self.output_path}")

        if response is not None:
            return response
        return Empty.Response()

    def toggle(self, request, response):
        """Toggles the node on or off"""
        self.run = not self.run
        self.get_logger().info("Running..." if self.run else "Stopping...")
        return response

    def make_dirs(self):
        """Creates the output directories"""
    
        self.output_path.mkdir(parents=True, exist_ok=True)
    
        (self.output_path / "rgb").mkdir(parents=True, exist_ok=True)
    
        if self.depth:
            (self.output_path / "depth").mkdir(parents=True, exist_ok=True)

def entrypoint(args=None):
    """Entrypoint for tyro"""
    rclpy.init(args=args)
    tyro.extras.set_accent_color("#367ac6")
    
    # TODO: use ros_runner sensor config
    config = tyro.cli(SaverConfig)
    saver = ROSSaver(config)
    
    try:
        rclpy.spin(saver)
    except KeyboardInterrupt:
        saver.get_logger().info("Keyboard interrupt, shutting down.\n")
    finally:
        saver.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    entrypoint()