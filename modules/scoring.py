"""Module 9: Explainable Rule-Based Heuristic Morphing Suspicion Scoring Engine."""

from __future__ import annotations

from typing import Any

FORENSIC_DISCLAIMER = (
    "HEURISTIC SCREENING NOTICE: This assessment is a rule-based Digital Image Processing "
    "heuristic screening tool based on pixel statistics, texture, smoothness, edges, and "
    "regional consistency. It is NOT scientifically validated proof of manipulation or "
    "authenticity, uses no trained ML/AI classifier, and should not be treated as certainty."
)


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _ramp_low(value: float, safe_high: float, alert_low: float) -> float:
    """Map lower measurements -> higher suspicion smoothly in [0, 1]."""
    if value >= safe_high:
        return 0.0
    if value <= alert_low:
        return 1.0
    return _clamp01((safe_high - value) / max(safe_high - alert_low, 1e-9))


def _ramp_high(value: float, safe_low: float, alert_high: float) -> float:
    """Map higher measurements -> higher suspicion smoothly in [0, 1]."""
    if value <= safe_low:
        return 0.0
    if value >= alert_high:
        return 1.0
    return _clamp01((value - safe_low) / max(alert_high - safe_low, 1e-9))


def analyze_morphing_suspicion(
    rgb_res: dict[str, Any],
    texture_res: dict[str, Any],
    smoothness_res: dict[str, Any],
    edge_res: dict[str, Any],
    region_res: dict[str, Any],
) -> dict[str, Any]:
    """Combine pixel-level DIP metrics into an explainable weighted heuristic assessment."""
    rgb_sum = rgb_res["summary"]
    tex_core = texture_res["core_stats"]
    tex_chi = texture_res["region_chi2"]
    smo = smoothness_res["metrics"]
    edg = edge_res["metrics"]
    reg_comp = region_res["comparisons"]
    flagged_regions = region_res["flagged_regions"]
    watch_regions = region_res["watch_regions"]

    # 1. High-Frequency & Laplacian Smoothness Decay (weight: 0.24)
    core_lap_norm = float(smo["core_lap_var_normalized"])
    blur_atten = float(smo["blur_attenuation_ratio"])
    s_lap_decay = _ramp_low(core_lap_norm, safe_high=0.34, alert_low=0.07)
    s_blur_loss = _ramp_low(blur_atten, safe_high=0.78, alert_low=0.45)
    ind_smooth_decay = round(0.60 * s_lap_decay + 0.40 * s_blur_loss, 4)

    # 2. Over-Smoothed Pixel & Local Variance Collapse (weight: 0.20)
    flat_ratio = float(smo["flat_pixel_ratio"])
    block_cv = float(smo["block_lap_var_cv"])
    s_flat = _ramp_high(flat_ratio, safe_low=0.38, alert_high=0.80)
    s_block_cv = _ramp_high(block_cv, safe_low=1.10, alert_high=2.40)
    ind_var_collapse = round(0.65 * s_flat + 0.35 * s_block_cv, 4)

    # 3. LBP Micro-Texture Entropy & Flat-Extrema Shift (weight: 0.20)
    core_ent59 = float(tex_core["entropy_59"])
    flat_ext = float(tex_core["flat_extrema_ratio"])
    core_border_chi = float(tex_chi["core_vs_border_59"])
    s_ent_drop = _ramp_low(core_ent59, safe_high=4.85, alert_low=3.65)
    s_extrema = _ramp_high(flat_ext, safe_low=0.17, alert_high=0.35)
    s_tex_chi = _ramp_high(core_border_chi, safe_low=0.14, alert_high=0.45)
    ind_texture = round(0.45 * s_ent_drop + 0.30 * s_extrema + 0.25 * s_tex_chi, 4)

    # 4. RGB Cross-Region & Channel Dispersion Consistency (weight: 0.14)
    core_bound_chi2 = float(rgb_sum["core_boundary_chi2"])
    mean_c_std = float(rgb_sum["mean_channel_std"])
    cheek_chi2 = float(reg_comp["cheek_bilateral_chi2"])
    s_rgb_bound = _ramp_high(core_bound_chi2, safe_low=0.45, alert_high=1.20)
    s_rgb_std = _ramp_low(mean_c_std, safe_high=42.0, alert_low=18.0)
    s_cheek_asym = _ramp_high(cheek_chi2, safe_low=0.22, alert_high=0.65)
    ind_rgb = round(0.45 * s_rgb_bound + 0.30 * s_rgb_std + 0.25 * s_cheek_asym, 4)

    # 5. Edge Continuity & Boundary Seam Anomaly (weight: 0.12)
    zc_int = float(edg["interior_zero_crossing_density"])
    bound_ratio = float(edg["boundary_transition_ratio"])
    frag_ratio = float(edg["edge_short_fragment_ratio"])
    s_zc_drop = _ramp_low(zc_int, safe_high=0.22, alert_low=0.06)
    s_bound_seam = _ramp_high(bound_ratio, safe_low=2.10, alert_high=4.20)
    s_frag = _ramp_high(frag_ratio, safe_low=0.25, alert_high=0.75)
    ind_edges = round(0.50 * s_zc_drop + 0.35 * s_bound_seam + 0.15 * s_frag, 4)

    # 6. Anatomical Region Smoothness Disparity (weight: 0.10)
    skin_struct_ratio = float(reg_comp["skin_to_structural_lap_ratio"])
    flagged_frac = min(1.0, len(flagged_regions) / 4.0)
    watch_frac = min(1.0, len(watch_regions) / 6.0)
    s_skin_gap = _ramp_low(skin_struct_ratio, safe_high=0.58, alert_low=0.18)
    ind_regional = round(0.45 * flagged_frac + 0.20 * watch_frac + 0.35 * s_skin_gap, 4)

    indicators = [
        {
            "id": "laplacian_smoothness_decay",
            "name": "High-Frequency & Laplacian Decay",
            "weight": 0.24,
            "normalized_score": ind_smooth_decay,
            "weighted_contribution": round(0.24 * ind_smooth_decay * 100.0, 2),
            "measurements": {
                "core_lap_var_normalized": core_lap_norm,
                "blur_attenuation_ratio": blur_atten,
            },
            "explanation": (
                f"Normalized facial-core Laplacian variance is {core_lap_norm:.4f} and drops by "
                f"{blur_atten * 100:.1f}% under sigma=1.5 Gaussian smoothing. Lower values suggest "
                "prior low-pass attenuation typical of warping/blending interpolation."
            ),
        },
        {
            "id": "local_variance_collapse",
            "name": "Local Intensity Variance & Flatness",
            "weight": 0.20,
            "normalized_score": ind_var_collapse,
            "weighted_contribution": round(0.20 * ind_var_collapse * 100.0, 2),
            "measurements": {
                "flat_pixel_ratio": flat_ratio,
                "block_lap_var_cv": block_cv,
            },
            "explanation": (
                f"{flat_ratio * 100:.1f}% of facial-core pixels lie in ultra-flat local neighborhoods "
                f"(9x9 box variance), with block Laplacian CV of {block_cv:.2f} measuring uneven "
                "regional detail preservation."
            ),
        },
        {
            "id": "lbp_texture_shift",
            "name": "LBP Micro-Texture Entropy & Extrema",
            "weight": 0.20,
            "normalized_score": ind_texture,
            "weighted_contribution": round(0.20 * ind_texture * 100.0, 2),
            "measurements": {
                "core_lbp_entropy_59": core_ent59,
                "flat_extrema_ratio": flat_ext,
                "core_vs_border_chi2": core_border_chi,
            },
            "explanation": (
                f"Core 59-bin uniform LBP Shannon entropy is {core_ent59:.3f} bits with "
                f"{flat_ext * 100:.1f}% monotonic extrema codes (0/255) and core-vs-border Chi-Square "
                f"distance of {core_border_chi:.4f}."
            ),
        },
        {
            "id": "rgb_distribution_consistency",
            "name": "RGB Cross-Region & Spread Consistency",
            "weight": 0.14,
            "normalized_score": ind_rgb,
            "weighted_contribution": round(0.14 * ind_rgb * 100.0, 2),
            "measurements": {
                "core_boundary_chi2": core_bound_chi2,
                "mean_channel_std": mean_c_std,
                "cheek_bilateral_chi2": cheek_chi2,
            },
            "explanation": (
                f"Inner-core vs outer-border RGB Chi-Square divergence is {core_bound_chi2:.4f}, "
                f"mean channel std is {mean_c_std:.2f}, and left/right cheek RGB divergence is "
                f"{cheek_chi2:.4f}."
            ),
        },
        {
            "id": "edge_boundary_anomaly",
            "name": "Edge Zero-Crossings & Seam Transition",
            "weight": 0.12,
            "normalized_score": ind_edges,
            "weighted_contribution": round(0.12 * ind_edges * 100.0, 2),
            "measurements": {
                "interior_zero_crossing_density": zc_int,
                "boundary_transition_ratio": bound_ratio,
                "edge_short_fragment_ratio": frag_ratio,
            },
            "explanation": (
                f"Interior Laplacian zero-crossing density is {zc_int:.4f}, boundary-to-interior "
                f"Sobel gradient ratio is {bound_ratio:.2f}x, and short edge fragment ratio is "
                f"{frag_ratio:.3f}."
            ),
        },
        {
            "id": "regional_disparity",
            "name": "Anatomical Region Smoothness Disparity",
            "weight": 0.10,
            "normalized_score": ind_regional,
            "weighted_contribution": round(0.10 * ind_regional * 100.0, 2),
            "measurements": {
                "flagged_region_count": len(flagged_regions),
                "watch_region_count": len(watch_regions),
                "skin_to_structural_lap_ratio": skin_struct_ratio,
            },
            "explanation": (
                f"{len(flagged_regions)} region(s) flagged and {len(watch_regions)} under watch; "
                f"skin-to-structural Laplacian variance ratio is {skin_struct_ratio:.3f}."
            ),
        },
    ]

    total_score = round(sum(item["weighted_contribution"] for item in indicators), 2)
    total_score = float(max(0.0, min(100.0, total_score)))

    if total_score < 32.0:
        tier = "Low Heuristic Suspicion"
        tier_code = "low"
        summary_statement = (
            "Pixel-level measurements show mostly natural micro-texture, balanced regional gradient "
            "distribution, and limited smoothing artifacts."
        )
    elif total_score < 58.0:
        tier = "Moderate Heuristic Anomaly"
        tier_code = "moderate"
        summary_statement = (
            "Moderate localized smoothing, texture entropy shifts, or cross-region inconsistencies "
            "were measured. These may result from compression, soft lighting, or blending."
        )
    else:
        tier = "Elevated Morphing Indicators"
        tier_code = "elevated"
        summary_statement = (
            "Multiple independent DIP indicators reflect suppressed micro-texture, high-frequency "
            "smoothing loss, or boundary/regional discontinuities consistent with pixel blending."
        )

    region_findings: list[dict[str, Any]] = []
    regions_dict = region_res["regions"]
    for key in flagged_regions + watch_regions:
        rinfo = regions_dict[key]
        reasons = []
        if rinfo["lbp_entropy_59"] < 4.25:
            reasons.append(f"reduced LBP entropy ({rinfo['lbp_entropy_59']:.2f} bits)")
        if rinfo["lbp_flat_extrema_ratio"] > 0.22:
            reasons.append(
                f"elevated monotonic LBP codes ({rinfo['lbp_flat_extrema_ratio']*100:.1f}%)"
            )
        if rinfo["flat_pixel_ratio"] > 0.45:
            reasons.append(
                f"high local flatness ({rinfo['flat_pixel_ratio']*100:.1f}% flat pixels)"
            )
        if rinfo["deviation_score"] >= 0.32:
            reasons.append(f"relative regional deviation ({rinfo['deviation_score']:.2f})")
        if not reasons:
            reasons.append(f"local variance {rinfo['local_variance_mean']:.2f}")

        region_findings.append(
            {
                "region": key,
                "label": rinfo["label"],
                "status": rinfo["status"],
                "deviation_score": rinfo["deviation_score"],
                "measurements": {
                    "local_variance_mean": rinfo["local_variance_mean"],
                    "laplacian_variance": rinfo["laplacian_variance"],
                    "lbp_entropy_59": rinfo["lbp_entropy_59"],
                    "flat_pixel_ratio": rinfo["flat_pixel_ratio"],
                    "sobel_mean": rinfo["sobel_mean"],
                },
                "reason": (
                    f"{rinfo['label']} marked '{rinfo['status'].upper()}' due to "
                    + ", ".join(reasons)
                    + "."
                ),
            }
        )

    return {
        "suspicion_score": total_score,
        "normalized_scalar": round(total_score / 100.0, 4),
        "risk_tier": tier,
        "tier_code": tier_code,
        "summary_statement": summary_statement,
        "indicators": indicators,
        "region_findings": region_findings,
        "flagged_regions": flagged_regions,
        "watch_regions": watch_regions,
        "disclaimer": FORENSIC_DISCLAIMER,
    }


def compute_heuristic_score(
    rgb_res: dict[str, Any],
    texture_res: dict[str, Any],
    smoothness_res: dict[str, Any],
    edge_res: dict[str, Any],
    region_res: dict[str, Any],
) -> dict[str, Any]:
    """Alias for analyze_morphing_suspicion matching modular naming."""
    return analyze_morphing_suspicion(
        rgb_res=rgb_res,
        texture_res=texture_res,
        smoothness_res=smoothness_res,
        edge_res=edge_res,
        region_res=region_res,
    )
