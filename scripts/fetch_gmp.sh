#!/bin/sh
# Fetch GMP development files without root (Debian/Ubuntu) into deps/root.
# Not needed if `sudo apt install libgmp-dev` is available.
set -e
cd "$(dirname "$0")/.."
mkdir -p deps/debs
cd deps/debs
apt-get download libgmp-dev libgmpxx4ldbl
cd ..
for d in debs/*.deb; do dpkg-deb -x "$d" root; done
echo "GMP extracted to deps/root"
