# jetson-mirror/target/gandalf

`./sync-drone.sh gandalf pull` writes the board's `~/target` here, so what is actually on Gandalf
can be diffed against `onboard/` (`./sync-drone.sh gandalf diff FILE`). `sync-drone.sh`
also reads this directory's existence as "gandalf is a known drone".

Everything under this folder except this file is ignored by git (`.gitignore`): the pulled tree is
a working copy of the board, not a second source tree.
