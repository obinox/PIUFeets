from __future__ import annotations

from piufeets.models import PresetName, StyleConfig, StyleWeights

PRESET_WEIGHTS: dict[PresetName, StyleWeights] = {
    # 정석 틀기: 빠른 교대(L/R)·±90° 틀기 우선, 여유 8비트에서 불필요한 180° 등지기/360° 회전은 더블스텝으로 회피
    "standard": StyleWeights(
        double_step=11.5,
        twist=1.1,
        back_twist=18.5,
        spin_bonus=0.65,
        bracket=8.5,
        move_speed=1.35,
        front_back_cross=1.6,
        side_bias=0.25,
    ),
    # 고난도 / 브라켓: 빠른 2노트·더블 중앙 구간에서도 브라켓 적극 허용, 깊은 틀기·회전 관대
    "bracket": StyleWeights(
        double_step=13.5,
        twist=0.9,
        back_twist=3.2,
        spin_bonus=0.55,
        bracket=1.4,
        move_speed=1.6,
        front_back_cross=1.2,
        side_bias=0.2,
    ),
    # 틀기 최소 / 입문: 크로스·회전·뒤돌기 페널티를 높이고 여유 구간에서 더블스텝 허용
    "low_twist": StyleWeights(
        double_step=3.8,
        twist=5.5,
        back_twist=16.0,
        spin_bonus=4.5,
        bracket=10.0,
        move_speed=1.2,
        front_back_cross=4.0,
        side_bias=0.45,
    ),
    "custom": StyleWeights(),
}


def get_style_weights(preset: PresetName) -> StyleWeights:
    return PRESET_WEIGHTS[preset].model_copy()


def resolve_style_config(style: StyleConfig | None) -> tuple[StyleConfig, StyleWeights]:
    if style is None:
        default_w = get_style_weights("standard")
        return StyleConfig(preset="standard", weights=default_w, heel_toe=False), default_w
    heel_toe = bool(style.heel_toe)
    if style.weights is not None:
        return (
            StyleConfig(preset=style.preset, weights=style.weights.model_copy(), heel_toe=heel_toe),
            style.weights.model_copy(),
        )
    resolved_w = get_style_weights(style.preset)
    return StyleConfig(preset=style.preset, weights=resolved_w, heel_toe=heel_toe), resolved_w
