# jetson-mirror/target/legolas

`./sync-drone.sh legolas pull` writes the board's `~/target` here, so what is actually on Legolas
can be diffed against `onboard/` (`./sync-drone.sh legolas diff FILE`). `sync-drone.sh`
also reads this directory's existence as "legolas is a known drone".

Everything under this folder except this file is ignored by git (`.gitignore`): the pulled tree is
a working copy of the board, not a second source tree.
