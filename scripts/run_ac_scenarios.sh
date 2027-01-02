#!/usr/bin/env bash
# SPDX-FileCopyrightText:  PyPSA-Earth and PyPSA-Eur Authors
#
# SPDX-License-Identifier: AGPL-3.0-or-later

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec python "${REPO_DIR}/scripts/run_ac_workflow.py" "$@"
