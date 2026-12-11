# jetson-mirror/target/frodo

`./sync-drone.sh frodo pull` writes the board's `~/target` here, so what is actually on Frodo
can be diffed against `onboard/` (`./sync-drone.sh frodo diff FILE`). `sync-drone.sh`
also reads this directory's existence as "frodo is a known drone".

Everything under this folder except this file is ignored by git (`.gitignore`): the pulled tree is
a working copy of the board, not a second source tree.
