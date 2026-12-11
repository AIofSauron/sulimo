"""aigp -- the autonomy stack's shared classes and primitives.

Lives under flight_client/ deliberately. That directory is already a sys.path
entry on both the laptop and the board (`sync-drone.sh push` sends it to
~/flight_client, and native/build.sh drops _eskf15_native there), so a package
here rides the existing deploy with no script, no sys.path and no build change.

Two things follow from being a sys.path directory rather than an installed
package: `aigp` is a GLOBAL top-level name on the board, so nothing anywhere
else may be called that; and this __init__.py has to exist, because two
__init__-less directories of the same name would merge as a namespace package,
which half-works and is worse than shadowing.

Nothing is re-exported here on purpose -- import the submodule you want, so the
import graph stays readable and a cycle is visible where it is created.
"""
