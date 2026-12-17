import math

from mzdenoise.targets.fit_ideal_target import (
    IdealTargetConfig,
    extract_ring_observations,
    fit_ideal_lattice,
    generate_ideal_image,
    sample_radial_profile_u,
)


def _phase_distance(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def test_generate_ideal_image_shape_and_range() -> None:
    image = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=64.0,
        center_y_px=48.0,
        s_px2=410.0,
        phi_rad=1.2,
    )

    assert tuple(image.shape) == (1, 96, 128)
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0


def test_fit_ideal_lattice_recovers_s_and_phase_on_procedural_image() -> None:
    true_s = 410.0
    true_phi = 1.2
    center = __import__("torch").tensor([64.0, 48.0])
    config = IdealTargetConfig(
        min_radius_px=5.0,
        max_radius_px=45.0,
        num_u=1024,
        num_angles=96,
        smooth_window=9,
        trend_window=129,
        ring_prominence_sigma=0.2,
        min_ring_spacing_s_fraction=0.2,
        s_min_px2=320.0,
        s_max_px2=500.0,
        coarse_s_candidates=181,
        optimize_steps=250,
        learning_rate=0.04,
        s_prior_weight=0.0,
    )
    image = generate_ideal_image(
        width=128,
        height=96,
        center_x_px=float(center[0]),
        center_y_px=float(center[1]),
        s_px2=true_s,
        phi_rad=true_phi,
    )

    profile = sample_radial_profile_u(image, center, config)
    observations = extract_ring_observations(profile, s_reference_px2=true_s, config=config)
    result = fit_ideal_lattice(
        observations,
        center=center,
        width=128,
        height=96,
        config=config,
        s_reference_px2=true_s,
    )

    assert result.ring_count >= 6
    assert abs(result.s_px2 - true_s) / true_s < 0.02
    assert _phase_distance(result.phi_rad, true_phi) < 0.15
    assert result.mean_abs_radius_deviation_px < 1.5
