#!/bin/bash
# Colab (Ubuntu 24.04): ROS 2 Jazzy + Nav2 for the nav_stack baseline. Log: /content/nav2_setup.log
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl gnupg lsb-release
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" > /etc/apt/sources.list.d/ros2.list
apt-get update -qq
apt-get install -y -qq ros-jazzy-ros-base ros-jazzy-navigation2 ros-jazzy-nav2-bringup
echo "nav2 setup done"
