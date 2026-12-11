#!/bin/bash
#
# ros_in_every_shell.sh -- every interactive terminal on this board sources ROS 2 Humble and the workspace, so
# `ros2 launch ...` works without typing the two `source` lines first.
#
# Run ON THE JETSON as the board's user (not root). `./sync-drone.sh DRONE push` runs it on every push and provision.sh
# on a new board, so nobody has to; safe to run again (the block is replaced, never added twice).
#
#   bash ~/target/ros_in_every_shell.sh            add (or refresh) the block in ~/.bashrc
#   bash ~/target/ros_in_every_shell.sh --remove   take it out
#
# What it writes: one marked block at the end of ~/.bashrc that sources /opt/ros/humble/setup.bash and
# ~/ros2_ws/install/setup.bash when they exist. Only interactive shells run it (the block checks `$-` itself, whatever
# the rest of ~/.bashrc does): a terminal, tmux, `ssh board` with no command. Scripts, `ssh board command` and the
# pushes are unchanged. Sourcing ROS 2's own setup scripts is ROS's install-path plumbing (the sole exception in CONTRIBUTING.md
# allows; it sets no run setting.
set -euo pipefail

rc=~/.bashrc
begin="# >>> aigp: ROS 2 in every interactive shell (onboard/ros_in_every_shell.sh) >>>"
end="# <<< aigp: ROS 2 in every interactive shell <<<"

remove=0
case "${1:-}" in
	"") ;;
	--remove) remove=1 ;;
	*) sed -n '3,12p' "$0"; exit 1 ;;
esac
[ "$(id -u)" != 0 ] || { echo "run as the board's user, not root: it edits that user's ~/.bashrc" >&2; exit 1; }

touch "$rc"
tmp=$(mktemp)
# the file without our block (whatever an earlier version of it wrote between the two markers)
awk -v b="$begin" -v e="$end" '$0 == b {skip = 1; next} $0 == e {skip = 0; next} !skip' "$rc" > "$tmp"
if [ "$remove" = 0 ]; then
	cat >> "$tmp" <<'BLOCK'
# >>> aigp: ROS 2 in every interactive shell (onboard/ros_in_every_shell.sh) >>>
case $- in *i*)
	if [ -f /opt/ros/humble/setup.bash ]; then source /opt/ros/humble/setup.bash; fi
	if [ -f ~/ros2_ws/install/setup.bash ]; then source ~/ros2_ws/install/setup.bash; fi
;; esac
# <<< aigp: ROS 2 in every interactive shell <<<
BLOCK
fi
if cmp -s "$tmp" "$rc"; then
	rm -f "$tmp"
	echo "~/.bashrc: ROS 2 block already $([ "$remove" = 0 ] && echo in place || echo absent)"
else
	cat "$tmp" > "$rc"      # write through, keeping the file's owner and mode
	rm -f "$tmp"
	echo "~/.bashrc: ROS 2 block $([ "$remove" = 0 ] && echo written || echo removed) (new terminals pick it up)"
fi
