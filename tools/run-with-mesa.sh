#!/bin/bash
# Run a command with the private Vulkan driver (Mesa 26.2.4), leaving the system
# driver untouched. Usage: run-with-mesa.sh <command...>
# An existing LD_LIBRARY_PATH is kept after the private directory.
set -u
root="${X5_ROOT:-$HOME/opt/x5-engine}"
export VK_DRIVER_FILES="$root/mesa/radeon_x5.json"
export LD_LIBRARY_PATH="$root/mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"
