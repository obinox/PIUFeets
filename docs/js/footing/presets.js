export const PRESET_WEIGHTS = {
  standard: {
    double_step: 11.5,
    twist: 1.1,
    back_twist: 18.5,
    spin_bonus: 0.65,
    bracket: 8.5,
    move_speed: 1.35,
    front_back_cross: 1.6,
    side_bias: 0.25,
  },
  bracket: {
    double_step: 13.5,
    twist: 0.9,
    back_twist: 3.2,
    spin_bonus: 0.55,
    bracket: 1.4,
    move_speed: 1.6,
    front_back_cross: 1.2,
    side_bias: 0.2,
  },
  low_twist: {
    double_step: 3.8,
    twist: 5.5,
    back_twist: 16.0,
    spin_bonus: 4.5,
    bracket: 10.0,
    move_speed: 1.2,
    front_back_cross: 4.0,
    side_bias: 0.45,
  },
  custom: {
    double_step: 12.0,
    twist: 1.2,
    back_twist: 4.5,
    spin_bonus: 0.65,
    bracket: 7.5,
    move_speed: 1.4,
    front_back_cross: 1.8,
    side_bias: 0.25,
  },
};

export function resolveStyleConfig(style) {
  if (!style) {
    const w = { ...PRESET_WEIGHTS.standard };
    return { style: { preset: "standard", weights: w, heel_toe: true }, weights: w };
  }
  const preset = style.preset || "standard";
  const base = PRESET_WEIGHTS[preset] || PRESET_WEIGHTS.standard;
  const w = style.weights ? { ...base, ...style.weights } : { ...base };
  const heel_toe = style.heel_toe === undefined ? true : Boolean(style.heel_toe);
  return { style: { preset, weights: w, heel_toe }, weights: w };
}
