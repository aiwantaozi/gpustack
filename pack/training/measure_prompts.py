"""Count initial rollout prompt tokens with the model's tokenizer.

The server runs this in a bounded CPU container with a 12-second budget, so it
uses the Transformers tokenizer and chat template directly instead of
importing ms-swift. For agentic GRPO the prompt includes the fact-lookup tool
schemas the rollout advertises.
"""

import json
import sys
from pathlib import Path

from agentic_rl import TOOLS
from training_job import model_reference


def count_prompts(request):
    from transformers import AutoTokenizer

    reference = model_reference(request["model_id"], request["model_source"])
    tokenizer = AutoTokenizer.from_pretrained(
        reference,
        revision=request.get("model_revision"),
        trust_remote_code=False,
        local_files_only=True,
    )
    tools = TOOLS if request["recipe"] == "agentic-grpo" else None
    encoded = tokenizer.apply_chat_template(
        conversation=request["prompts"],
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )
    return [len(ids) for ids in encoded["input_ids"]]


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    counts = count_prompts(request)
    Path(sys.argv[2]).write_text(json.dumps({"counts": counts}))
