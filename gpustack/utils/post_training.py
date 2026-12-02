def is_training_worker(worker) -> bool:
    return (getattr(worker, "labels", None) or {}).get("post-training") == "enabled"


def is_tokenizer_preview_worker(worker) -> bool:
    labels = getattr(worker, "labels", None) or {}
    return is_training_worker(worker) or (
        labels.get("post-training-tokenizer-preview") == "enabled"
    )


def is_training_workload(workload) -> bool:
    return (workload.labels or {}).get("type") == "post-training"
