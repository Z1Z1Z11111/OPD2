# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List
import re


def webshop_projection(actions: List[str], require_memory: bool = False):
    """Extract `<action>...</action>` and validate `<think>/<action>` (and optional `<memory>`) formatting."""
    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]
        if original_str == "__inactive__":
            continue
        actions[i] = actions[i].lower()

        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = actions[i].find(start_tag)
        end_idx = actions[i].find(end_tag)
        try:
            if start_idx == -1 or end_idx == -1:
                actions[i] = actions[i][-30:]
                continue

            extracted_action = actions[i][start_idx + len(start_tag) : end_idx].strip().lower()
            actions[i] = extracted_action
            valids[i] = 1
        except Exception:
            actions[i] = actions[i][-30:]
            continue

        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valids[i] = 0

        if require_memory:
            lower_orig = original_str.lower()
            m_start = lower_orig.find("<memory>")
            m_end = lower_orig.find("</memory>")
            if (
                m_start == -1
                or m_end == -1
                or m_end <= m_start
                or not lower_orig[m_start + 8 : m_end].strip()
                or m_end >= start_idx
            ):
                valids[i] = 0

        if re.search(r"[\u4e00-\u9fff]", original_str):
            valids[i] = 0

    return actions, valids
