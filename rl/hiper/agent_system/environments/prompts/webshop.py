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

# --------------------- WebShop --------------------- #
WEBSHOP_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_SELF_MEMORY_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, maintain your concise working memory (current goal/state, key facts discovered, checked items/options, and remaining steps) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_SELF_MEMORY_TEMPLATE_WITH_MEM_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, update your concise working memory (current goal/state, key facts discovered, checked items/options, and remaining steps) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_SELF_MEMORY_TEMPLATE_WITH_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, update your concise working memory (current goal/state, key facts discovered, checked items/options, and remaining steps) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""


WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, maintain your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags (`Status: target=...; item=none|<asin>; selected=none|<k=v, ...>`, `Entities: none` or viable candidate items `<asin> [price=...]`, `Checked: none` or comma-separated ruled-out ASINs). Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_WITH_MEM_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags. Keep `target=...` unchanged, truthfully update `item=` and currently clicked `selected=` options, record only viable non-disqualified candidates in `Entities`, append ruled-out ASINs as bare IDs in `Checked`, and retain still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_WITH_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{available_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags. Keep `target=...` unchanged, truthfully update `item=` and currently clicked `selected=` options, record only viable non-disqualified candidates in `Entities`, append ruled-out ASINs as bare IDs in `Checked`, and retain still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""


def render_webshop_self_memory_prompt(
    task_description: str,
    step_count: int,
    history_length: int,
    action_history: str,
    current_observation: str,
    available_actions: str,
    previous_memory: str = "",
    schema: str = "v2",
) -> str:
    """Render WebShop prompt for model-maintained `<memory>` episodes."""
    sc = str(schema or "v2").lower()
    if sc == "webshop_v3_1":
        tpl_no_his = WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_NO_HIS
        tpl_mem_no_his = WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_WITH_MEM_NO_HIS
        tpl_with_his = WEBSHOP_SELF_MEMORY_V3_1_TEMPLATE_WITH_HIS
    else:
        tpl_no_his = WEBSHOP_SELF_MEMORY_TEMPLATE_NO_HIS
        tpl_mem_no_his = WEBSHOP_SELF_MEMORY_TEMPLATE_WITH_MEM_NO_HIS
        tpl_with_his = WEBSHOP_SELF_MEMORY_TEMPLATE_WITH_HIS

    if step_count == 0:
        return tpl_no_his.format(
            task_description=task_description,
            current_step=1,
            current_observation=current_observation,
            available_actions=available_actions,
        )

    mem_clean = (previous_memory or "").strip()
    memory_section = f"Your previous working memory:\n{mem_clean}\n" if mem_clean else ""

    if history_length <= 0:
        return tpl_mem_no_his.format(
            task_description=task_description,
            step_count=step_count,
            memory_section=memory_section,
            current_step=step_count + 1,
            current_observation=current_observation,
            available_actions=available_actions,
        )

    return tpl_with_his.format(
        task_description=task_description,
        step_count=step_count,
        history_length=history_length,
        action_history=action_history,
        memory_section=memory_section,
        current_step=step_count + 1,
        current_observation=current_observation,
        available_actions=available_actions,
    )
