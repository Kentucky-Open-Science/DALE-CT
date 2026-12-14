"""
Frozen ViT backbones for the dense (slice-level and patch-level) probes.

  - evn13/DALE-CT-U, -G1, -G2, -D1, -D2  (timm ViT-L, patch_size=16, img_size=512, no registers)
  - Kentucky-Open-Science/Finetuned-DINOv2-Chest-CT  (HF transformers, patch_size=14, img_size=518, 4 registers)

Usage:
    from utils.hf_backbone_loader import load_backbone, BACKBONE_SPECS
    model, spec = load_backbone("dale_ct_d2")
"""

import torch
import torch.nn as nn


def _dale_ct_spec(name):
    """The five DALE-CT encoders share one architecture: ViT-L/16, one input channel."""
    return {
        "repo_id": f"evn13/{name}",
        "backbone_type": "timm",
        "patch_size": 16,
        "native_img_size": 512,
        "in_chans": 1,
        "embed_dim": 1024,
        "num_register_tokens": 0,
        "display_name": name,
    }


# --- Model specifications ---
BACKBONE_SPECS = {
    "dale_ct_u": _dale_ct_spec("DALE-CT-U"),
    "dale_ct_g1": _dale_ct_spec("DALE-CT-G1"),
    "dale_ct_g2": _dale_ct_spec("DALE-CT-G2"),
    "dale_ct_d1": _dale_ct_spec("DALE-CT-D1"),
    "dale_ct_d2": _dale_ct_spec("DALE-CT-D2"),
    "dinov2_ct": {
        "repo_id": "Kentucky-Open-Science/Finetuned-DINOv2-Chest-CT",
        "backbone_type": "hf",
        "patch_size": 14,
        "native_img_size": 518,
        "in_chans": 1,
        "embed_dim": 1024,
        "num_register_tokens": 4,
        "display_name": "Finetuned DINOv2",
    },
}

# All model keys in canonical order
ALL_MODEL_KEYS = ["dinov2_ct", "dale_ct_u", "dale_ct_g1", "dale_ct_g2", "dale_ct_d1", "dale_ct_d2"]


def load_backbone_timm(repo_id: str, in_chans: int, patch_size: int, img_size: int,
                       weights_path: str | None = None) -> nn.Module:
    """
    Load a timm-based DALE-CT backbone from the Hugging Face Hub, or from a local
    safetensors checkpoint when weights_path is given.

    Uses the pattern from the model card:
        timm.create_model("vit_large_patch14_dinov2", ...)
        hf_hub_download + safetensors load_file
    """
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    src = weights_path if weights_path is not None else f"{repo_id}/model.safetensors"
    print(f"[Backbone] Loading timm model from {src}")
    print(f"           in_chans={in_chans}, patch_size={patch_size}, img_size={img_size}")

    model = timm.create_model(
        "vit_large_patch14_dinov2",
        pretrained=False,
        num_classes=0,
        in_chans=in_chans,
        patch_size=patch_size,
        img_size=img_size,
        dynamic_img_size=True,
    )

    if weights_path is not None:
        state_dict = load_file(weights_path)
    else:
        model_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        state_dict = load_file(model_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[Backbone] WARNING missing keys ({len(missing)}): {missing[:5]}"
              f"{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[Backbone] INFO unexpected keys ({len(unexpected)}): {unexpected[:5]}"
              f"{'...' if len(unexpected) > 5 else ''}")
    model.eval()

    print(f"[Backbone] Loaded successfully.")
    return model


def load_backbone_hf(repo_id: str, attn_implementation: str | None = None) -> nn.Module:
    """
    Load a HuggingFace transformers-based DINOv2 backbone.

    Uses the pattern from the model card:
        AutoModel.from_pretrained(repo_id, trust_remote_code=True)

    attn_implementation: if set (e.g. "eager"), requested at load time. Needed to
    materialize attention matrices — DINOv2 defaults to "sdpa" which silently
    ignores output_attentions=True.
    """
    from transformers import AutoModel

    print(f"[Backbone] Loading HF transformers model from {repo_id}")

    kwargs = {"trust_remote_code": True}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModel.from_pretrained(repo_id, **kwargs)
    model.eval()

    print(f"[Backbone] Loaded successfully.")
    return model


def load_backbone(model_key: str, attn_implementation: str | None = None) -> tuple:
    """
    Load a frozen backbone by model key.

    Args:
        model_key: A key of BACKBONE_SPECS ('dale_ct_u', ..., 'dale_ct_d2', 'dinov2_ct').
        attn_implementation: forwarded to HF loader only (e.g. "eager" to
            materialize attentions). timm path is unaffected.

    Returns:
        (model, spec_dict) where model is a frozen nn.Module and spec_dict
        contains the model specification.
    """
    if model_key not in BACKBONE_SPECS:
        raise ValueError(
            f"Unknown model_key '{model_key}'. "
            f"Must be one of: {list(BACKBONE_SPECS.keys())}"
        )

    spec = BACKBONE_SPECS[model_key]
    backbone_type = spec["backbone_type"]

    if backbone_type == "timm":
        model = load_backbone_timm(
            repo_id=spec["repo_id"],
            in_chans=spec["in_chans"],
            patch_size=spec["patch_size"],
            img_size=spec["native_img_size"],
            weights_path=spec.get("weights_path"),
        )
    elif backbone_type == "hf":
        model = load_backbone_hf(repo_id=spec["repo_id"],
                                 attn_implementation=attn_implementation)
    else:
        raise ValueError(f"Unknown backbone_type: {backbone_type}")

    # Freeze
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    return model, spec


def extract_cls_token(model, x: torch.Tensor, backbone_type: str,
                      num_register_tokens: int = 0) -> torch.Tensor:
    """
    Run backbone and extract [CLS] token.

    Args:
        model: Frozen ViT backbone.
        x: Input tensor [B, C, H, W].
        backbone_type: "timm" or "hf".
        num_register_tokens: Number of register tokens to skip (DINOv2 has 4).

    Returns:
        cls_token: [B, embed_dim]
    """
    if backbone_type == "timm":
        out = model.forward_features(x)
        if out.dim() == 3:
            return out[:, 0, :]
        else:
            return out
    else:
        out = model(pixel_values=x)
        if hasattr(out, 'last_hidden_state'):
            return out.last_hidden_state[:, 0, :]
        elif hasattr(out, 'pooler_output') and out.pooler_output is not None:
            return out.pooler_output
        elif out.dim() == 3:
            return out[:, 0, :]
        else:
            return out


def extract_patch_tokens(model, x: torch.Tensor, backbone_type: str,
                         num_register_tokens: int = 0) -> torch.Tensor:
    """
    Run backbone and extract patch tokens (excluding CLS and registers).

    Args:
        model: Frozen ViT backbone.
        x: Input tensor [B, C, H, W].
        backbone_type: "timm" or "hf".
        num_register_tokens: Number of register tokens to skip.

    Returns:
        patch_tokens: [B, N_patches, embed_dim]
    """
    if backbone_type == "timm":
        out = model.forward_features(x)
        if out.dim() == 3:
            hidden = out
        else:
            raise RuntimeError(
                f"Expected backbone output of shape [B, N, D], got {out.shape}"
            )
    else:
        out = model(pixel_values=x)
        if hasattr(out, 'last_hidden_state'):
            hidden = out.last_hidden_state
        elif out.dim() == 3:
            hidden = out
        else:
            raise RuntimeError(
                f"Expected backbone output of shape [B, N, D], got {out.shape}"
            )

    # Remove [CLS] token (index 0) and register tokens (indices 1..num_register_tokens)
    patch_tokens = hidden[:, 1 + num_register_tokens:, :]
    return patch_tokens
