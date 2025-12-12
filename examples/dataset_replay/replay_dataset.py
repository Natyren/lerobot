# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script demonstrates how to replay actions from an already collected dataset
on a follower robot arm.

It shows:
- Loading a LeRobotDataset from HuggingFace Hub or local storage
- Exploring dataset metadata and structure
- Iterating through episode frames
- Sending recorded actions directly to the robot

This is a simplified example that replays joint actions directly without any
kinematics transformations (no leader arm, no EE conversion).

Usage:
    1. Update HF_REPO_ID with your dataset repository ID
    2. Update the robot port in SO100FollowerConfig
    3. Run: python replay_dataset.py

Example:
    python examples/dataset_replay/replay_dataset.py
"""

import time
from pprint import pprint

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.robots.so100_follower.config_so100_follower import SO100FollowerConfig
from lerobot.robots.so100_follower.so100_follower import SO100Follower
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say

# Configuration - Update these values for your setup
EPISODE_IDX = 0
HF_REPO_ID = "<hf_username>/<dataset_repo_id>"  # e.g., "your_username/so100_pick_place"
ROBOT_PORT = "/dev/tty.usbmodem5A460814411"  # Update with your robot's port


def explore_dataset_metadata(repo_id: str) -> LeRobotDatasetMetadata:
    """
    Load and explore dataset metadata without downloading the actual data.
    This is useful for understanding the dataset structure before committing to download.
    """
    print("=" * 60)
    print("EXPLORING DATASET METADATA")
    print("=" * 60)

    # Load only metadata (lightweight, no actual data downloaded yet)
    ds_meta = LeRobotDatasetMetadata(repo_id)

    # Display key information
    print(f"\nDataset: {repo_id}")
    print(f"Total episodes: {ds_meta.total_episodes}")
    print(f"Total frames: {ds_meta.total_frames}")
    avg_frames = ds_meta.total_frames / ds_meta.total_episodes if ds_meta.total_episodes > 0 else 0
    print(f"Average frames per episode: {avg_frames:.1f}")
    print(f"FPS: {ds_meta.fps}")
    print(f"Robot type: {ds_meta.robot_type}")

    print("\nCamera keys:")
    for key in ds_meta.camera_keys:
        print(f"  - {key}")

    print("\nTasks defined in dataset:")
    pprint(ds_meta.tasks)

    print("\nFeatures available:")
    pprint(ds_meta.features)

    print("\nDataset summary:")
    print(ds_meta)

    return ds_meta


def load_episode_data(repo_id: str, episode_idx: int) -> LeRobotDataset:
    """
    Load a specific episode from the dataset.
    This downloads only the data needed for the selected episode.
    """
    print("=" * 60)
    print(f"LOADING EPISODE {episode_idx}")
    print("=" * 60)

    # Load only the specific episode we want to replay
    dataset = LeRobotDataset(repo_id, episodes=[episode_idx])

    print(f"\nLoaded episode: {dataset.episodes}")
    print(f"Number of frames in episode: {dataset.num_frames}")
    print(f"Dataset FPS: {dataset.fps}")

    # Access the action feature information
    action_feature = dataset.features[ACTION]
    print(f"\nAction feature details:")
    print(f"  Shape: {action_feature['shape']}")
    print(f"  Names: {action_feature['names']}")

    return dataset


def replay_episode(dataset: LeRobotDataset, robot: SO100Follower, episode_idx: int):
    """
    Replay the actions from a dataset episode on the robot.
    """
    print("=" * 60)
    print("REPLAYING EPISODE")
    print("=" * 60)

    # Filter to get only frames from our episode
    # (needed since dataset V3.0 chunks episodes together)
    episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] == episode_idx)
    actions = episode_frames.select_columns(ACTION)

    print(f"\nReplaying {len(episode_frames)} frames at {dataset.fps} FPS")
    print("Press Ctrl+C to stop early\n")

    log_say(f"Replaying episode {episode_idx}", blocking=True)

    try:
        for idx in range(len(episode_frames)):
            t0 = time.perf_counter()

            # Get the recorded action from dataset
            # Convert from tensor to dictionary with motor names
            # The robot expects keys ending with ".pos", so we ensure the format is correct
            action = {}
            for i, name in enumerate(dataset.features[ACTION]["names"]):
                # Handle different naming conventions in datasets:
                # - Some datasets store names without ".pos" suffix
                # - Some datasets have "main_" prefix (older format)
                key = name.removeprefix("main_")
                if not key.endswith(".pos"):
                    key = f"{key}.pos"
                action[key] = float(actions[idx][ACTION][i])

            # Send action to robot
            robot.send_action(action)

            # Maintain the original recording FPS
            elapsed = time.perf_counter() - t0
            precise_sleep(max(1.0 / dataset.fps - elapsed, 0.0))

            # Progress indicator
            if idx % 30 == 0:  # Print every ~1 second at 30 FPS
                print(f"  Frame {idx}/{len(episode_frames)}")

    except KeyboardInterrupt:
        print("\n\nReplay interrupted by user")

    print("\nReplay complete!")


def main():
    # Step 1: Explore the dataset metadata
    print("\n" + "=" * 60)
    print("DATASET REPLAY EXAMPLE")
    print("=" * 60 + "\n")

    # Optional: First explore the metadata to understand the dataset
    # Comment this out if you already know your dataset structure
    try:
        explore_dataset_metadata(HF_REPO_ID)
    except Exception as e:
        print(f"Could not load metadata: {e}")
        print("Make sure to update HF_REPO_ID with a valid dataset repository ID\n")
        return

    # Step 2: Load the specific episode we want to replay
    dataset = load_episode_data(HF_REPO_ID, EPISODE_IDX)

    # Step 3: Initialize and connect the robot
    print("\n" + "=" * 60)
    print("CONNECTING TO ROBOT")
    print("=" * 60)

    robot_config = SO100FollowerConfig(
        port=ROBOT_PORT,
        id="follower_arm",
        use_degrees=True,
    )
    robot = SO100Follower(robot_config)
    robot.connect()

    if not robot.is_connected:
        raise RuntimeError("Failed to connect to robot!")

    print(f"Connected to robot on port {ROBOT_PORT}")

    try:
        # Step 4: Replay the episode
        replay_episode(dataset, robot, EPISODE_IDX)
    finally:
        # Always disconnect the robot cleanly
        print("\nDisconnecting robot...")
        robot.disconnect()
        print("Done!")


if __name__ == "__main__":
    main()

