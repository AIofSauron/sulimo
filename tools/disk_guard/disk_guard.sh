#!/usr/bin/env bash
home_dir=~
# disk_guard.sh -- refuse to start work when the Windows C: drive is nearly full. Exit 0 = enough room, 1 = below the threshold, 2 = cannot read.
# Usage:  tools/disk_guard/disk_guard.sh && <cmd>      [--min-gb N] [--path P] [--list]
#   --min-gb N threshold in GB free (default 44);  --path P filesystem to check (default /mnt/c in WSL, else /).
#   --list        also print the regenerable bulk (never deletes): flight tap.mkv files, render/scratch trees, __pycache__.
#                 Roots searched: --roots (colon-separated, default ~).  Deleting is for you to do by hand.
set -u
MIN=44
P=""
LIST=0
ROOTSPEC=$home_dir
while [ $# -gt 0 ]; do
	case "$1" in
	--min-gb) MIN=$2; shift 2 ;;
	--path) P=$2; shift 2 ;;
	--list) LIST=1; shift ;;
	--roots) ROOTSPEC=$2; shift 2 ;;
	-h | --help) sed -n 2,7p "$0"; exit 0 ;;
	*) echo "disk_guard: unknown arg $1" >&2; exit 2 ;;
	esac
done
if [ -z "$P" ]; then
	if [ -d /mnt/c ]; then P=/mnt/c; else P=/; fi
fi
FREE=$(df -BG --output=avail "$P" 2>/dev/null | tail -1 | tr -dc 0-9)
if [ -z "$FREE" ]; then echo "disk_guard: cannot read free space of $P" >&2; exit 2; fi
if [ "$LIST" = 1 ]; then
	echo "== regenerable bulk (listing only, nothing deleted)"
	IFS=: read -r -a ROOTS <<<"$ROOTSPEC"
	for r in "${ROOTS[@]}"; do
		[ -d "$r" ] || continue
		find "$r" -xdev \( -name tap.mkv -o -name '__pycache__' -o -name 'render*' -type d -o -name 'scratch*' -type d \) \
			-not -path '*/node_modules/*' -prune -print0 2>/dev/null | xargs -0 -r du -sh 2>/dev/null | sort -rh | head -40
	done
fi
if [ "$FREE" -lt "$MIN" ]; then
	echo "disk_guard: REFUSED, $P has ${FREE} GB free, below --min-gb $MIN (clear regenerable bulk: --list)" >&2
	exit 1
fi
echo "disk_guard: ok, $P has ${FREE} GB free (min $MIN)"
