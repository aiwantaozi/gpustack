"""Compare a base model and its downloaded LoRA adapter on paired JSONL cases."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def indexed_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate case ID: {row['id']}")
            rows[row["id"]] = row
    return rows


def paired_cases(prompts, references):
    prompts = indexed_rows(prompts)
    references = indexed_rows(references)
    if not prompts or prompts.keys() != references.keys():
        raise ValueError("Prompt and reference files must contain the same case IDs.")
    return [
        {"id": item, "messages": prompt["messages"], "label": references[item]["label"]}
        for item, prompt in prompts.items()
    ]


def category(output):
    try:
        value = json.loads(output)
    except ValueError:
        return None
    if isinstance(value, dict) and set(value) == {"category"}:
        return value["category"] if isinstance(value["category"], str) else None
    return None


def extract_adapter(archive, target):
    with ZipFile(archive) as bundle:
        for name in ADAPTER_FILES:
            if bundle.namelist().count(name) != 1:
                raise ValueError(f"Adapter ZIP must contain exactly one {name}.")
            with bundle.open(name) as source, (target / name).open("wb") as destination:
                shutil.copyfileobj(source, destination)
    return json.loads((target / "adapter_config.json").read_text(encoding="utf-8"))


def decode(model, tokenizer, prompts, generation, batch_size, device):
    import torch

    model.eval()
    all_outputs = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            inputs = tokenizer(
                prompts[start : start + batch_size], padding=True, return_tensors="pt"
            ).to(device)
            generated = model.generate(**inputs, generation_config=generation)
            all_outputs.extend(
                tokenizer.batch_decode(
                    generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
                )
            )
    return all_outputs


def first_logits(model, tokenizer, prompt, device):
    import torch

    with torch.inference_mode():
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        return model(**inputs).logits[0, -1].float().cpu()


def comparison_report(cases, baseline, candidate):
    pairs = []
    totals = {
        "baseline": {"format_valid": 0, "correct": 0},
        "candidate": {"format_valid": 0, "correct": 0},
        "changed_categories": 0,
    }
    for index, case in enumerate(cases):
        row = {"id": case["id"], "label": case["label"]}
        for name, outputs in (("baseline", baseline), ("candidate", candidate)):
            answer = category(outputs[index])
            row[name] = {"response": outputs[index], "category": answer}
            totals[name]["format_valid"] += int(answer is not None)
            totals[name]["correct"] += int(answer == case["label"])
        totals["changed_categories"] += int(
            row["baseline"]["category"] != row["candidate"]["category"]
        )
        pairs.append(row)
    return {"evaluated": len(cases), **totals, "cases": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("adapter_zip", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.max_new_tokens) < 1:
        parser.error(
            "Batch size, thread count and output token budget must be positive."
        )
    if not args.model.is_dir():
        parser.error("Provide the local base snapshot used for training.")
    cases = paired_cases(args.prompts, args.labels)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model_path = str(args.model.resolve())
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [
        tokenizer.apply_chat_template(
            case["messages"], tokenize=False, add_generation_prompt=True
        )
        for case in cases
    ]
    generation = GenerationConfig(
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    with tempfile.TemporaryDirectory(prefix="post-training-adapter-") as temp:
        config = extract_adapter(args.adapter_zip, Path(temp))
        trained_base = Path(config["base_model_name_or_path"])
        if (
            not trained_base.is_absolute()
            or trained_base.resolve() != args.model.resolve()
        ):
            parser.error(
                "The adapter's base model path differs from the evaluation snapshot."
            )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).to(device)
        model.eval()
        before = first_logits(model, tokenizer, prompts[0], device)
        baseline = decode(
            model, tokenizer, prompts, generation, args.batch_size, device
        )
        adapted = PeftModel.from_pretrained(model, temp, is_trainable=False)
        adapted.eval()
        after = first_logits(adapted, tokenizer, prompts[0], device)
        candidate = decode(
            adapted, tokenizer, prompts, generation, args.batch_size, device
        )

    report = comparison_report(cases, baseline, candidate)
    report.update(
        base_model=model_path,
        adapter_sha256=hashlib.sha256(args.adapter_zip.read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        device=args.device,
        decoding={"do_sample": False, "max_new_tokens": args.max_new_tokens},
        first_prompt_max_logit_delta=(after - before).abs().max().item(),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}))


if __name__ == "__main__":
    main()
