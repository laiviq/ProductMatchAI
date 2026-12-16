from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.models.base import resolve_device, synchronize, local_checkpoint, checkpoint_revision

BASE_MODEL = "openai/clip-vit-base-patch16"


def attach_lora(model, rank=8, alpha=16, dropout=0.05):
    
    from peft import LoraConfig, get_peft_model
    targets = [name for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and name.endswith(("q_proj", "v_proj"))
               and ".self_attn." in name]
    if not targets or not any(name.startswith("vision_model") for name in targets) or not any(name.startswith("text_model") for name in targets):
        raise RuntimeError("CLIP attention q/v modules were not found in both towers")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapter = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha,
                              lora_dropout=dropout, target_modules=targets, bias="none"))
    return adapter, targets


class MatchingHead(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bias = nn.Parameter(torch.tensor(-2.0))

    def forward(self, cosine):
        return self.log_scale.exp().clamp(max=100) * cosine + self.bias


class PairDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(str(row.image_path)) as image:
            copied = image.convert("RGB").copy()
        return copied, str(row.text), float(row.label)


def _limit(frame, maximum, seed):
    if maximum and len(frame) > int(maximum):
        
        from sklearn.model_selection import train_test_split
        frame, _ = train_test_split(frame, train_size=int(maximum),
                                    stratify=frame.negative_type, random_state=seed)
    return frame.reset_index(drop=True)


def train(config: dict, resume: str | None = None) -> dict:
    from peft import PeftModel
    from transformers import CLIPModel, CLIPProcessor

    settings = config.get("training", {})
    seed = int(settings.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = resolve_device(config.get("device", "auto"))
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    train_path = Path(config.get("data", {}).get("processed_dir", "data/processed")) / "train.csv"
    validation_path = train_path.with_name("validation.csv")
    train_frame = _limit(pd.read_csv(train_path), settings.get("max_train_pairs"), seed)
    validation_frame = _limit(pd.read_csv(validation_path), settings.get("max_validation_pairs"), seed)
    if set(train_frame.label.unique()) != {0, 1} or set(validation_frame.label.unique()) != {0, 1}:
        raise ValueError("Training and validation both require positive and negative pairs")
    if set(train_frame.product_id) & set(validation_frame.product_id):
        raise ValueError("Training/validation product leakage")

    processor = CLIPProcessor.from_pretrained(local_checkpoint(BASE_MODEL))
    base_model = CLIPModel.from_pretrained(local_checkpoint(BASE_MODEL))
    head = MatchingHead().to(device)
    target_modules = []
    if resume:
        checkpoint = Path(resume)
        model = PeftModel.from_pretrained(base_model, str(checkpoint), is_trainable=True)
        head.load_state_dict(torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True))
        target_modules = list(model.peft_config["default"].target_modules)
    else:
        model, target_modules = attach_lora(base_model, rank=int(settings.get("rank", 8)),
                           alpha=int(settings.get("alpha", 16)), dropout=float(settings.get("dropout", .05)))
    
    model.peft_config["default"].base_model_name_or_path = BASE_MODEL
    model = model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters")
    optimizer = torch.optim.AdamW(trainable + list(head.parameters()),
                                 lr=float(settings.get("learning_rate", 1e-4)), weight_decay=0.01)
    initial = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
               if parameter.requires_grad}
    parameter_counts = {"trainable_adapter": sum(p.numel() for p in trainable),
                        "trainable_head": sum(p.numel() for p in head.parameters()),
                        "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad)}
    print("LoRA parameter counts:", json.dumps(parameter_counts), flush=True)
    start_epoch, best_loss, bad_epochs = 0, float("inf"), 0
    history = []
    output = Path(settings.get("output_dir", "checkpoints"))
    output.mkdir(parents=True, exist_ok=True)
    if resume:
        state = torch.load(Path(resume) / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    optimizer_state[key] = value.to(device)
        start_epoch = state["epoch"]
        best_loss = state["best_loss"]
        bad_epochs = state["bad_epochs"]
        history = state["history"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "mps" and state.get("mps_rng") is not None:
            torch.mps.set_rng_state(state["mps_rng"])
        if device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def collate(rows):
        images, texts, labels = zip(*rows)
        values = processor(images=list(images), text=list(texts), padding=True,
                           truncation=True, max_length=77, return_tensors="pt")
        return values, torch.tensor(labels, dtype=torch.float32)

    batch_size = int(settings.get("batch_size", 16))
    train_loader = DataLoader(PairDataset(train_frame), batch_size=batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate)
    validation_loader = DataLoader(PairDataset(validation_frame), batch_size=batch_size,
                                   num_workers=0, collate_fn=collate)
    criterion = nn.BCEWithLogitsLoss()
    accumulation = int(settings.get("gradient_accumulation_steps", 4))
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")

    def logits_for(values):
        values = {key: value.to(device) for key, value in values.items()}
        image = F.normalize(model.get_image_features(pixel_values=values["pixel_values"]), dim=-1)
        text_values = {key: value for key, value in values.items() if key != "pixel_values"}
        text = F.normalize(model.get_text_features(**text_values), dim=-1)
        return head((image * text).sum(dim=-1))

    def save_checkpoint(folder, epoch):
        folder.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(folder), safe_serialization=True)
        (folder / "README.md").write_text(
            "# CLIP + LoRA\n\n"
            "База: openai/clip-vit-base-patch16.\n"
            f"Сохранено после эпохи {epoch}; лучший validation BCE: {best_loss:.6f}.\n\n"
            "Адаптеры обучены на товарных парах; основные веса CLIP заморожены.\n"
            "Параметры и история находятся в соседних файлах и checkpoints/history.csv.\n",
            encoding="utf-8",
        )
        torch.save(head.state_dict(), folder / "head.pt")
        state = {"epoch": epoch, "best_loss": best_loss, "bad_epochs": bad_epochs,
                 "optimizer": optimizer.state_dict(), "history": history,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                 "torch_rng": torch.get_rng_state(), "config": config,
                 "mps_rng": torch.mps.get_rng_state() if device == "mps" else None,
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None}
        torch.save(state, folder / "training_state.pt")

    previous_elapsed = float(history[-1].get("elapsed_seconds",0)) if history else 0.0
    started = time.perf_counter()
    epochs = int(settings.get("epochs", 5))
    for epoch in range(start_epoch, epochs):
        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss, train_count = 0.0, 0
        for index, (values, labels) in enumerate(train_loader):
            logits = logits_for(values)
            loss = criterion(logits, labels.to(device))
            
            window_start = (index // accumulation) * accumulation
            window_size = min(accumulation, len(train_loader) - window_start)
            (loss / window_size).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable + list(head.parameters()), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_loss += float(loss.detach().item()) * len(labels)
            train_count += len(labels)
            if (index + 1) % 10 == 0 or index + 1 == len(train_loader):
                print(f"epoch={epoch+1} batch={index+1}/{len(train_loader)} loss={loss.item():.5f}", flush=True)
        model.eval()
        head.eval()
        validation_loss, validation_count = 0.0, 0
        all_logits, all_labels = [], []
        with torch.no_grad():
            for values, labels in validation_loader:
                logits = logits_for(values)
                loss = criterion(logits, labels.to(device))
                validation_loss += float(loss.item()) * len(labels)
                validation_count += len(labels)
                all_logits.extend(logits.detach().cpu().tolist())
                all_labels.extend(labels.tolist())
        from sklearn.metrics import balanced_accuracy_score
        record = {"epoch": epoch + 1, "train_loss": train_loss / train_count,
                  "validation_loss": validation_loss / validation_count,
                  "validation_balanced_accuracy_at_logit0": float(balanced_accuracy_score(all_labels, np.asarray(all_logits) >= 0)),
                  "elapsed_seconds": previous_elapsed + time.perf_counter() - started,
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(record)
        improved = record["validation_loss"] < best_loss - 1e-6
        if improved:
            best_loss, bad_epochs = record["validation_loss"], 0
        else:
            bad_epochs += 1
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if improved:
            save_checkpoint(output / "lora_best", epoch + 1)
        save_checkpoint(output / "lora_last", epoch + 1)
        print(json.dumps(record), flush=True)
        if bad_epochs >= int(settings.get("early_stopping_patience", 2)):
            break

    adapter_delta_squared = 0.0
    updated_tensors = 0
    for name, parameter in model.named_parameters():
        if name in initial:
            delta = parameter.detach().cpu() - initial[name]
            adapter_delta_squared += float(delta.square().sum().item())
            updated_tensors += int(bool(torch.any(delta != 0)))
    if len(history) > start_epoch and adapter_delta_squared == 0:
        raise RuntimeError("Training did not change adapter weights")
    synchronize(device)
    summary = {"base_model": BASE_MODEL, "base_revision": checkpoint_revision(BASE_MODEL, base_model), "device": device, "seed": seed,
               "parameter_counts": parameter_counts, "target_modules": sorted(target_modules),
               "train_pairs": len(train_frame), "validation_pairs": len(validation_frame),
               "epochs_completed": history[-1]["epoch"] if history else start_epoch,
               "best_validation_loss": best_loss, "best_checkpoint": str(output / "lora_best"),
               "adapter_update_l2": math.sqrt(adapter_delta_squared), "updated_adapter_tensors": updated_tensors,
               "training_seconds": previous_elapsed + time.perf_counter() - started,
               "resumed_from": resume, "hyperparameters": settings}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(7, 4))
    frame = pd.DataFrame(history)
    if not frame.empty:
        axis.plot(frame.epoch, frame.train_loss, "o-", label="train BCE")
        axis.plot(frame.epoch, frame.validation_loss, "o-", label="validation BCE")
    axis.set(xlabel="Epoch", ylabel="BCEWithLogitsLoss", title="CLIP + LoRA: training")
    axis.legend()
    fig.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("reports/figures/lora_loss.png", dpi=150)
    plt.close(fig)
    del model, base_model, optimizer, trainable
    import gc
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary
