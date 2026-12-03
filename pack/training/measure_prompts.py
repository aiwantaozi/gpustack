"""Count initial rollout prompt tokens using the training image's tokenizer and TRL template."""

import json
import sys
from pathlib import Path

from agentic_rl import ToolUseGame
from train import model_reference


def count_prompts(request):
    from transformers import AutoTokenizer

    reference = model_reference(request["model_id"], request["model_source"])
    tokenizer = AutoTokenizer.from_pretrained(
        reference,
        revision=request.get("model_revision"),
        trust_remote_code=False,
        local_files_only=True,
    )
    tools = None
    template = None
    if request["recipe"] == "agentic-grpo":
        from trl.chat_template_utils import (
            get_training_chat_template,
            is_chat_template_prefix_preserving,
        )

        env = ToolUseGame(None)
        tools = [env.list_fact_keys, env.lookup]
        if not is_chat_template_prefix_preserving(tokenizer):
            template = get_training_chat_template(tokenizer)
    # GRPOTrainer._tokenize_prompts and DistillationTrainer use the generation
    # prompt and per-environment tools for conversational text inputs.
    encoded = tokenizer.apply_chat_template(
        conversation=request["prompts"],
        tools=tools,
        chat_template=template,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )
    return [len(ids) for ids in encoded["input_ids"]]


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    counts = count_prompts(request)
    Path(sys.argv[2]).write_text(json.dumps({"counts": counts}))
