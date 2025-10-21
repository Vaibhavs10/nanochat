"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import os
import re
import glob
import json
import shutil
import tempfile
import logging
from typing import Optional, Tuple

import torch
from huggingface_hub import HfApi, snapshot_download

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer, RustBPETokenizer, HuggingFaceTokenizer
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)

DEFAULT_HF_INFERENCE_REPO = "karpathy/nanochat-d32"

def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data):
    assert int(os.environ.get('RANK', 0)) == 0 # prevent footguns for now
    os.makedirs(checkpoint_dir, exist_ok=True)
    # Save the model state (parameters)
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    torch.save(model_data, model_path)
    log0(f"Saved model file to: {model_path}")
    # Save the optimizer state (useful for SFT or any other fine-tuning)
    if optimizer_data is not None:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}.pt")
        torch.save(optimizer_data, optimizer_path)
        log0(f"Saved optimizer file to: {optimizer_path}")
    # Save the metadata dict as json
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "w") as f:
        json.dump(meta_data, f, indent=2)
    log0(f"Saved metadata file to: {meta_path}")


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False):
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device)
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location=device)
    # Load the metadata
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "r") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, tokenizer_loader=None):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, step, device, load_optimizer=False)
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.lstrip("_orig_mod."): v for k, v in model_data.items()}
    model_config_kwargs = meta_data["model_config"]
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    with torch.device("meta"):
        model = GPT(model_config)
    # Load the model state
    model.to_empty(device=device)
    model.init_weights() # note: this is dumb, but we need to init the rotary embeddings. TODO: fix model re-init
    model.load_state_dict(model_data, strict=True, assign=True)
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # Load the Tokenizer
    if tokenizer_loader is not None:
        tokenizer = tokenizer_loader()
    else:
        tokenizer = get_tokenizer()
    # Sanity check: compatibility between model and tokenizer
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"]
    return model, tokenizer, meta_data


def find_largest_model(checkpoint_dir):
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoint_dir) if os.path.isdir(os.path.join(checkpoint_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)), reverse=True)
    return model_tags[0]


def find_last_step(checkpoint_dir):
    # Look into checkpoint_dir and find model_<step>.pt with the highest step
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "model_*.pt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    last_step = int(max(os.path.basename(f).split("_")[-1].split(".")[0] for f in checkpoint_files))
    return last_step

# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(checkpoint_dir, step, device, phase)
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    hf_repo = kwargs.pop("hf_repo", None)
    phase = kwargs.get("phase")
    device = args[0] if args else None

    model_dir = {
        "base": "base_checkpoints",
        "mid": "mid_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)

    try:
        return load_model_from_dir(checkpoints_dir, *args, **kwargs)
    except FileNotFoundError:
        pass

    repo_candidate = hf_repo
    if repo_candidate is None and phase == "eval" and source == "sft":
        repo_candidate = DEFAULT_HF_INFERENCE_REPO

    if repo_candidate:
        assert device is not None, "Device must be provided when loading from Hugging Face."
        model_tag = kwargs.get("model_tag")
        step = kwargs.get("step")
        return load_model_from_hf(
            repo_candidate,
            device=device,
            phase=phase,
            model_tag=model_tag,
            step=step,
        )

    raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir} and no Hugging Face repo provided.")


def _parse_step_from_filename(filename: str) -> Optional[int]:
    match = re.search(r"model_(\d+)\.pt$", filename)
    if match:
        return int(match.group(1))
    return None


def _discover_checkpoint_directory(root: str, model_tag: Optional[str], step: Optional[int]) -> Tuple[str, int]:
    candidate_dirs = []
    if model_tag:
        tagged_dir = os.path.join(root, model_tag)
        if os.path.isdir(tagged_dir):
            candidate_dirs.append(tagged_dir)
    for dirpath, _, filenames in os.walk(root):
        if any(re.match(r"model_\d+\.pt$", fname) for fname in filenames):
            candidate_dirs.append(dirpath)
    seen = set()
    candidate_dirs = [d for d in candidate_dirs if not (d in seen or seen.add(d))]
    if not candidate_dirs:
        raise FileNotFoundError(f"No checkpoint files found in snapshot at {root}")

    selected_dir = None
    selected_step = None
    for directory in candidate_dirs:
        if step is not None:
            target = os.path.join(directory, f"model_{step:06d}.pt")
            if os.path.exists(target):
                return directory, step
            continue
        model_files = glob.glob(os.path.join(directory, "model_*.pt"))
        for path in model_files:
            path_step = _parse_step_from_filename(os.path.basename(path))
            if path_step is None:
                continue
            if selected_step is None or path_step > selected_step:
                selected_dir = directory
                selected_step = path_step
    if selected_dir is None or selected_step is None:
        raise FileNotFoundError(f"Unable to locate checkpoint files in snapshot at {root}")
    return selected_dir, selected_step


def _load_snapshot_tokenizer(snapshot_path: str):
    tokenizer_locations = [
        snapshot_path,
        os.path.join(snapshot_path, "tokenizer"),
    ]
    for location in tokenizer_locations:
        tokenizer_pkl = os.path.join(location, "tokenizer.pkl")
        tokenizer_json = os.path.join(location, "tokenizer.json")
        if os.path.isfile(tokenizer_pkl):
            log0(f"Loading tokenizer from {tokenizer_pkl}")
            return RustBPETokenizer.from_directory(location)
        if os.path.isfile(tokenizer_json):
            log0(f"Loading tokenizer from {tokenizer_json}")
            return HuggingFaceTokenizer.from_directory(location)
    log0("Tokenizer artifacts not found in snapshot. Falling back to local tokenizer cache.")
    return get_tokenizer()


def load_model_from_hf(repo_id, device, phase, model_tag=None, step=None):
    log0(f"Downloading model from Hugging Face Hub repo: {repo_id}")
    snapshot_path = snapshot_download(repo_id=repo_id)
    checkpoint_dir, resolved_step = _discover_checkpoint_directory(snapshot_path, model_tag, step)
    log0(f"Resolved checkpoint directory {checkpoint_dir} (step {resolved_step:06d}) for repo {repo_id}")
    tokenizer_loader = lambda: _load_snapshot_tokenizer(snapshot_path)
    model, tokenizer, meta_data = build_model(checkpoint_dir, resolved_step, device, phase, tokenizer_loader=tokenizer_loader)
    return model, tokenizer, meta_data


def push_checkpoint_to_hf(checkpoint_dir, step, repo_id, *, commit_message=None):
    check_pattern = os.path.join(checkpoint_dir, f"*_{step:06d}.*")
    files_to_upload = glob.glob(check_pattern)
    if not files_to_upload:
        raise FileNotFoundError(f"No checkpoint artifacts for step {step} found in {checkpoint_dir}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    if commit_message is None:
        commit_message = f"Upload checkpoint step {step:06d}"

    with tempfile.TemporaryDirectory(prefix="nanochat_hub_upload_") as tmpdir:
        for path in files_to_upload:
            shutil.copy2(path, os.path.join(tmpdir, os.path.basename(path)))

        tokenizer_dir = os.path.join(get_base_dir(), "tokenizer")
        if os.path.isdir(tokenizer_dir):
            dest_tokenizer_dir = os.path.join(tmpdir, "tokenizer")
            shutil.copytree(tokenizer_dir, dest_tokenizer_dir, dirs_exist_ok=True)
            for filename in ["tokenizer.pkl", "token_bytes.pt", "tokenizer.json"]:
                src = os.path.join(tokenizer_dir, filename)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(tmpdir, filename))

        log0(f"Pushing checkpoint step {step:06d} to Hugging Face Hub repo {repo_id}")
        commit_info = api.upload_folder(
            folder_path=tmpdir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
    log0(f"Uploaded checkpoint to {repo_id} with commit {commit_info.commit_id}")
    return commit_info

