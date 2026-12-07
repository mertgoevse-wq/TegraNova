#!/usr/bin/env bash
# Installs the devkitPro toolchain (switch-dev group) inside Ubuntu.
# Requires root. Used by scripts/build_switch.sh and CI.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq wget ca-certificates xz-utils zstd bzip2
cd /tmp
wget -q -O install-devkitpro-pacman https://apt.devkitpro.org/install-devkitpro-pacman
chmod +x install-devkitpro-pacman
yes | ./install-devkitpro-pacman
source /etc/profile.d/devkit-env.sh 2>/dev/null || true
export DEVKITPRO=/opt/devkitpro
/opt/devkitpro/pacman/bin/pacman -Sy --noconfirm
/opt/devkitpro/pacman/bin/pacman -S --noconfirm --needed switch-dev switch-mbedtls switch-curl switch-libpng
/opt/devkitpro/devkitA64/bin/aarch64-none-elf-g++ --version | head -2
echo "DKP_INSTALL_OK"
