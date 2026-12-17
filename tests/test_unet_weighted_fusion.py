import torch

from mzdenoise.models import UNetWeightedFusion, build_model
from mzdenoise.models.unet_weighted_fusion import TemporalWeightedFusion


def test_temporal_weighted_fusion_initializes_to_mean() -> None:
    fusion = TemporalWeightedFusion(4, use_std=True)
    features = torch.rand(2, 10, 4, 5, 6)

    out = fusion(features)

    assert torch.allclose(out, features.mean(dim=1), atol=1e-6)


def test_unet_weighted_fusion_output_shape_and_range() -> None:
    model = UNetWeightedFusion(
        channels=[4, 8, 16, 24],
        input_frames=10,
        output_activation="sigmoid",
        gradient_checkpointing=False,
    )
    model.eval()
    video = torch.rand(2, 10, 1, 65, 73)

    with torch.no_grad():
        pred = model(video)

    assert tuple(pred.shape) == (2, 1, 65, 73)
    assert float(pred.min()) >= 0.0
    assert float(pred.max()) <= 1.0
    assert not hasattr(model.encoder, "F5")


def test_model_factory_builds_weighted_fusion_model() -> None:
    model = build_model(
        {
            "model": {
                "name": "unet_weighted_fusion",
                "channels": [4, 8, 16, 24],
                "input_frames": 10,
                "gradient_checkpointing": False,
            }
        }
    )

    assert isinstance(model, UNetWeightedFusion)
