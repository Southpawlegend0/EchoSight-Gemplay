"""Theme definitions for EchoSight // GemPlay.

Two built-in themes:
  - 'echosight' (Default): Sampled directly from the EchoSight logo — deep midnight
    obsidian surfaces, luminous sonar cyan accents, and electric blue highlights.
  - 'dark': Classic neutral dark charcoal theme for users who prefer standard slate/gray.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    key: str
    display_name: str
    bg_root: str
    bg_tabview: str
    bg_card: str
    bg_well: str
    bg_btn_secondary: str
    bg_btn_secondary_hover: str
    border_card: str
    border_subtle: str
    accent: str
    accent_hover: str
    accent_text: str
    accent_soft_bg: str
    text_primary: str
    text_muted: str
    success: str
    success_bg: str
    danger: str
    danger_bg: str
    warn: str
    warn_bg: str
    hud_bg: str
    hud_border: str
    tab_selected: str = "#0e7490"
    danger_idle_bg: str = "#1a1218"
    danger_idle_border: str = "#381d25"
    danger_idle_text: str = "#6e4b54"
    danger_soft_text: str = "#fca5a5"


ECHOSIGHT_THEME = ThemePalette(
    key="echosight",
    display_name="EchoSight Sonar (Logo Default)",
    bg_root="#070b12",
    bg_tabview="#0a101b",
    bg_card="#0d1522",
    bg_well="#080d16",
    bg_btn_secondary="#112033",
    bg_btn_secondary_hover="#18304c",
    border_card="#183148",
    border_subtle="#13263a",
    accent="#1fd4f4",
    accent_hover="#0ea5c6",
    accent_text="#04131c",
    accent_soft_bg="#0c2638",
    text_primary="#eef8ff",
    text_muted="#7fa6c4",
    success="#22d3a6",
    success_bg="#0c2a24",
    danger="#f43f5e",
    danger_bg="#35111b",
    warn="#f59e0b",
    warn_bg="#33240d",
    hud_bg="#080e18",
    hud_border="#1b4360",
)

CLASSIC_DARK_THEME = ThemePalette(
    key="dark",
    display_name="Classic Dark",
    bg_root="#111318",
    bg_tabview="#151820",
    bg_card="#1a1e28",
    bg_well="#12151c",
    bg_btn_secondary="#242936",
    bg_btn_secondary_hover="#31384a",
    border_card="#2b3142",
    border_subtle="#232836",
    accent="#3b82f6",
    accent_hover="#2563eb",
    accent_text="#ffffff",
    accent_soft_bg="#1b2a44",
    text_primary="#f1f5f9",
    text_muted="#94a3b8",
    success="#22c55e",
    success_bg="#143322",
    danger="#ef4444",
    danger_bg="#3b161b",
    warn="#f59e0b",
    warn_bg="#3b2b12",
    hud_bg="#12151c",
    hud_border="#2d3548",
    tab_selected="#3b82f6",
)

THEMES: dict[str, ThemePalette] = {
    "echosight": ECHOSIGHT_THEME,
    "dark": CLASSIC_DARK_THEME,
}


def get_theme(key: str | None) -> ThemePalette:
    return THEMES.get((key or "echosight").lower(), ECHOSIGHT_THEME)
