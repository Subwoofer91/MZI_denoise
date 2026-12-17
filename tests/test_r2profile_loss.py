import torch

from mzdenoise.physics.r2profile import R2InnerFFTPeriodicLoss, R2PeriodicLoss, R2SectorPeriodicLoss
from mzdenoise.targets.fit_ideal_target import generate_ideal_image
from mzdenoise.training.losses import LossWeights, MZCompositeLoss, NonRadialLowFreqStainLoss


def test_periodic_loss_is_differentiable_and_penalizes_wrong_s() -> None:
    true_s = 360.0
    center = torch.tensor([[64.0, 48.0]])
    image = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=true_s,
        phi_rad=0.7,
    ).unsqueeze(0)
    pred = image.clone().requires_grad_(True)
    loss_fn = R2PeriodicLoss(
        {
            "min_radius_px": 5.0,
            "max_radius_fraction": 0.45,
            "num_angles": 64,
            "num_u": 512,
            "trend_window": 65,
            "smooth_window": 3,
        },
        {
            "peak_search_lower_k0_ratio": 0.45,
            "peak_search_upper_k0_ratio": 1.55,
            "leakage_keep_lower_k0_ratio": 0.80,
            "leakage_keep_upper_k0_ratio": 1.20,
            "peak_temperature": 0.15,
        },
    )

    correct = loss_fn(pred, target_s=torch.tensor([true_s]), center=center)
    wrong = loss_fn(pred, target_s=torch.tensor([true_s * 1.4]), center=center)
    total = correct["peak"].mean() + correct["spread"].mean() + correct["leakage"].mean()
    total.backward()

    assert torch.isfinite(total)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert float(correct["peak"].mean()) < float(wrong["peak"].mean())


def test_sector_periodic_loss_is_differentiable_and_penalizes_wrong_s() -> None:
    true_s = 360.0
    center = torch.tensor([[64.0, 48.0]])
    image = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=true_s,
        phi_rad=0.7,
    ).unsqueeze(0)
    pred = image.clone().requires_grad_(True)
    loss_fn = R2SectorPeriodicLoss(
        {
            "min_radius_px": 5.0,
            "max_radius_fraction": 0.45,
            "num_u": 256,
            "trend_window": 65,
            "smooth_window": 3,
        },
        {
            "num_sectors": 8,
            "angles_per_sector": 8,
            "peak_search_lower_k0_ratio": 0.45,
            "peak_search_upper_k0_ratio": 1.55,
            "leakage_keep_lower_k0_ratio": 0.80,
            "leakage_keep_upper_k0_ratio": 1.20,
            "peak_temperature": 0.15,
        },
    )

    correct = loss_fn(pred, target_s=torch.tensor([true_s]), center=center)
    wrong = loss_fn(pred, target_s=torch.tensor([true_s * 1.4]), center=center)
    total = correct["peak"].mean() + correct["spread"].mean() + correct["leakage"].mean()
    total.backward()

    assert torch.isfinite(total)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert float(correct["peak"].mean()) < float(wrong["peak"].mean())


def test_inner_fft_periodic_loss_is_differentiable_and_penalizes_wrong_s() -> None:
    true_s = 360.0
    center = torch.tensor([[64.0, 48.0]])
    image = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=true_s,
        phi_rad=0.7,
    ).unsqueeze(0)
    pred = image.clone().requires_grad_(True)
    loss_fn = R2InnerFFTPeriodicLoss(
        {
            "min_radius_px": 5.0,
            "max_radius_fraction": 0.45,
            "periods": 4.5,
            "num_angles": 64,
            "num_u": 512,
            "smooth_window": 1,
            "peak_search_lower_k0_ratio": 0.45,
            "peak_search_upper_k0_ratio": 1.55,
            "leakage_keep_lower_k0_ratio": 0.80,
            "leakage_keep_upper_k0_ratio": 1.20,
            "peak_temperature": 0.15,
        }
    )

    correct = loss_fn(pred, target_s=torch.tensor([true_s]), center=center)
    wrong = loss_fn(pred, target_s=torch.tensor([true_s * 1.4]), center=center)
    total = correct["loss"].mean()
    total.backward()

    assert torch.isfinite(total)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert float(correct["peak"].mean()) < float(wrong["peak"].mean())


def test_nonradial_stain_loss_is_zero_for_identical_images() -> None:
    target = torch.zeros(1, 1, 64, 64)
    center = torch.tensor([[32.0, 32.0]])
    loss_fn = NonRadialLowFreqStainLoss(
        {
            "kernel_size": 9,
            "radius_bin_size_px": 2.0,
            "max_radius_fraction": 0.48,
        }
    )

    loss = loss_fn(target, target, center=center)

    assert float(loss.mean()) < 1e-8


def test_nonradial_stain_loss_penalizes_nonradial_low_frequency_residual() -> None:
    height, width = 80, 96
    center = torch.tensor([[48.0, 40.0]])
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    radius = torch.sqrt((xx.float() - 48.0).square() + (yy.float() - 40.0).square())
    radial_residual = 0.08 * torch.cos(radius / 5.0)
    blob = 0.18 * torch.exp(
        -((xx.float() - 68.0).square() + (yy.float() - 28.0).square()) / (2.0 * 8.0**2)
    )
    target = torch.zeros(1, 1, height, width)
    radial_pred = target + radial_residual.view(1, 1, height, width)
    blob_pred = (target + blob.view(1, 1, height, width)).requires_grad_(True)
    loss_fn = NonRadialLowFreqStainLoss(
        {
            "kernel_size": 11,
            "radius_bin_size_px": 2.0,
            "max_radius_fraction": 0.48,
            "beta": 0.01,
        }
    )

    radial_loss = loss_fn(radial_pred, target, center=center).mean()
    blob_loss = loss_fn(blob_pred, target, center=center).mean()
    blob_loss.backward()

    assert torch.isfinite(blob_loss)
    assert blob_pred.grad is not None
    assert torch.isfinite(blob_pred.grad).all()
    assert float(blob_loss) > float(radial_loss) + 1e-4


def test_composite_loss_uses_inner_fft_periodic_term_for_gradients() -> None:
    true_s = 360.0
    center = torch.tensor([[64.0, 48.0]])
    target = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=true_s,
        phi_rad=0.7,
    ).unsqueeze(0)
    pred = target.clone().requires_grad_(True)
    loss_fn = MZCompositeLoss(
        {
            "physics": {
                "r2_fft": {
                    "min_radius_px": 5.0,
                    "max_radius_fraction": 0.45,
                    "num_angles": 64,
                    "num_u": 256,
                },
                "inner_fft_periodic": {
                    "min_radius_px": 5.0,
                    "max_radius_fraction": 0.45,
                    "periods": 4.5,
                    "num_angles": 64,
                    "num_u": 256,
                    "smooth_window": 1,
                    "peak_search_lower_k0_ratio": 0.45,
                    "peak_search_upper_k0_ratio": 1.55,
                    "leakage_keep_lower_k0_ratio": 0.80,
                    "leakage_keep_upper_k0_ratio": 1.20,
                    "peak_temperature": 0.15,
                },
            }
        }
    )

    values = loss_fn(
        pred,
        target,
        target_s=torch.tensor([true_s]),
        weights=LossWeights(alpha=0.0, inner_fft_periodic=1.0),
        target_center=center,
    )
    values["loss"].backward()

    assert torch.isfinite(values["inner_fft_periodic"])
    assert torch.isfinite(values["inner_fft_periodic_peak"])
    assert torch.isfinite(values["inner_fft_periodic_spread"])
    assert torch.isfinite(values["inner_fft_periodic_leakage"])
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_composite_loss_uses_sector_periodic_term_for_gradients() -> None:
    true_s = 360.0
    center = torch.tensor([[64.0, 48.0]])
    target = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=true_s,
        phi_rad=0.7,
    ).unsqueeze(0)
    pred = target.clone().requires_grad_(True)
    loss_fn = MZCompositeLoss(
        {
            "physics": {
                "r2_fft": {
                    "min_radius_px": 5.0,
                    "max_radius_fraction": 0.45,
                    "num_angles": 64,
                    "num_u": 256,
                },
                "r2_sector_periodic": {
                    "min_radius_px": 5.0,
                    "max_radius_fraction": 0.45,
                    "num_u": 256,
                    "trend_window": 65,
                    "smooth_window": 3,
                    "num_sectors": 8,
                    "angles_per_sector": 8,
                    "peak_search_lower_k0_ratio": 0.45,
                    "peak_search_upper_k0_ratio": 1.55,
                    "leakage_keep_lower_k0_ratio": 0.80,
                    "leakage_keep_upper_k0_ratio": 1.20,
                    "peak_temperature": 0.15,
                },
            }
        }
    )

    values = loss_fn(
        pred,
        target,
        target_s=torch.tensor([true_s]),
        weights=LossWeights(
            alpha=0.0,
            sector_periodic_peak=1.0,
            sector_periodic_spread=1.0,
            sector_periodic_leakage=1.0,
        ),
        target_center=center,
    )
    values["loss"].backward()

    assert torch.isfinite(values["sector_periodic"])
    assert torch.isfinite(values["sector_periodic_peak"])
    assert torch.isfinite(values["sector_periodic_spread"])
    assert torch.isfinite(values["sector_periodic_leakage"])
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
