#!/usr/bin/env bash
# Pack the two dataset upload fields from the sample tree.
set -euo pipefail

demo_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd -- "$demo_dir/data"
cmake -E tar cf ../calibration.zip --format=zip calibration
cmake -E tar cf ../validation.zip --format=zip dataset.json validation
