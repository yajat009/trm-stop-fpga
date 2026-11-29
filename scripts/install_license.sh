#!/bin/sh
# Copy an AMD node-locked license file to the server and check it.
#   scripts/install_license.sh ~/Downloads/Xilinx.lic [host]
set -e
LIC=${1:?usage: install_license.sh <file.lic> [host]}
HOST=${2:-balboa}
grep -q "HOSTID=6c92cf271bc0" "$LIC" || echo "warning: license is not locked to balboa (6c92cf271bc0)"
ssh "$HOST" "mkdir -p .Xilinx && chmod 700 .Xilinx"
scp -q "$LIC" "$HOST:.Xilinx/Xilinx.lic"
ssh "$HOST" "chmod 600 .Xilinx/Xilinx.lic"
echo "installed on $HOST as ~/.Xilinx/Xilinx.lic"
