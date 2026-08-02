#!/bin/bash

curl -X POST http://localhost:8042/tools/execute-script --data-binary @route_dicoms.lua -v
mkdir -p /home/workspace/routed_dicoms
export PATH="/opt/aihcnd-applications/dcmtk-3.6.5-linux-x86_64-static/bin:$PATH"
storescp 106 -v -aet HIPPOAI -od /home/workspace/routed_dicoms --sort-on-study-uid st