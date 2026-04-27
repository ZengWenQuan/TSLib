#!/bin/bash
# Sync MSTFN_Ablation_ChannelMix scripts to remote server

# Local directory (without trailing slash to create the directory on remote)
SOURCE_DIR="scripts/MSTFN_Ablation_ChannelMix"

# Remote details
REMOTE_USER="DM14"
REMOTE_HOST="192.168.100.195"
REMOTE_PORT="10018"
REMOTE_PARENT_DIR="/home/DM14/workspace/TSLib/scripts/"

echo "Syncing $SOURCE_DIR to $REMOTE_USER@$REMOTE_HOST:$REMOTE_PARENT_DIR..."

# Use scp instead of rsync because rsync is missing on remote
# -P specifies port, -r enables recursive copy
scp -P "$REMOTE_PORT" -r \
    "$SOURCE_DIR" \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PARENT_DIR}"

echo "Sync complete."
