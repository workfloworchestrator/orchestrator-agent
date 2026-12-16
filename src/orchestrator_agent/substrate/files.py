# Copyright 2019-2026 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The file operations substrate mode's stores on ``/data`` share: private folders, and syncing a folder's entries."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["PRIVATE_DIRECTORY", "PRIVATE_FILE", "fsync_directory", "make_private"]

PRIVATE_DIRECTORY = 0o700
PRIVATE_FILE = 0o600


def make_private(directory: Path) -> bool:
    """Create the directory for the runtime alone; whether it was created (one that exists is left as it is)."""
    try:
        directory.mkdir(mode=PRIVATE_DIRECTORY)
    except FileExistsError:
        return False
    directory.chmod(PRIVATE_DIRECTORY)  # the umask may have taken bits off; the mode is the one asked for
    return True


def fsync_directory(directory: Path) -> None:
    """Make the directory's entries (a file renamed into it, a folder made in it) durable."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
