# jetson-mirror/target/gimli

`./sync-drone.sh gimli pull` writes the board's `~/target` here, so what is actually on Gimli
can be diffed against `onboard/` (`./sync-drone.sh gimli diff FILE`). `sync-drone.sh`
also reads this directory's existence as "gimli is a known drone".

Everything under this folder except this file is ignored by git (`.gitignore`): the pulled tree is
a working copy of the board, not a second source tree.
