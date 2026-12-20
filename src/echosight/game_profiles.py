"""Per-game prompt & keybinding profile loader (configs/game_profiles/*.yaml)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from html import escape as _xml_escape
from pathlib import Path


@dataclass(frozen=True)
class GameProfile:
    slug: str
    game_name: str
    key_description: str
    goal: str
    notes: str = ""
    path: Path | None = None

    def format_prompt_block(self) -> str:
        """Render the Lumine-2-style <game_name> / <key_description> / <goal> context block (XML-escaped)."""
        lines = [
            f"<game_name>{_xml_escape(self.game_name)}</game_name>",
            f"<key_description>\n{_xml_escape(self.key_description.strip())}\n</key_description>",
        ]
        if self.goal.strip():
            lines.append(f"<goal>{_xml_escape(self.goal.strip())}</goal>")
        return "\n".join(lines)


def _parse_simple_yaml(text: str) -> dict[str, str]:
    """Parse flat key: value and literal block (|) YAML without requiring PyYAML."""
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return {str(k): str(v or "") for k, v in loaded.items()}
    except ImportError:
        pass

    data: dict[str, str] = {}
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if ":" in raw and not raw[0].isspace():
            key, rest = raw.split(":", 1)
            key = key.strip()
            val = rest.strip()
            if val in ("|", "|-", ">", ">-"):
                block_lines: list[str] = []
                idx += 1
                indent: int | None = None
                while idx < len(lines):
                    ln = lines[idx]
                    if ln.strip() == "":
                        block_lines.append("")
                        idx += 1
                        continue
                    leading = len(ln) - len(ln.lstrip(" "))
                    if leading == 0:
                        break
                    if indent is None:
                        indent = leading
                    block_lines.append(ln[min(indent, leading) :])
                    idx += 1
                data[key] = "\n".join(block_lines).rstrip()
                continue
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            data[key] = val
        idx += 1
    return data


_PROFILE_ALIASES: dict[str, str] = {
    "schedulei": "schedule1",
    "cyberpunk": "cyberpunk2077",
    "sotf": "sonsoftheforest",
    "dl2": "dyinglight2",
}


def default_profiles_dir() -> Path:
    """Resolve configs/game_profiles in both source checkout and PyInstaller --onefile (_MEIPASS) (H-19)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "configs" / "game_profiles"
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().parent.parent.parent / "configs" / "game_profiles"


def load_game_profile(game: str, profiles_dir: Path | None = None) -> GameProfile | None:
    """Find and load a game profile matching *game* (by filename slug, game_name, or alias)."""
    root = profiles_dir or default_profiles_dir()
    if not root.exists():
        return None
    norm_query = "".join(ch for ch in game.lower() if ch.isalnum())
    norm_query = _PROFILE_ALIASES.get(norm_query, norm_query)
    if not norm_query:
        return None

    for yaml_path in sorted(root.glob("*.yaml")):
        raw = _parse_simple_yaml(yaml_path.read_text(encoding="utf-8"))
        slug = raw.get("slug") or yaml_path.stem
        game_name = raw.get("game_name") or slug
        cand_slug = "".join(ch for ch in slug.lower() if ch.isalnum())
        cand_name = "".join(ch for ch in game_name.lower() if ch.isalnum())
        if norm_query in (cand_slug, cand_name):
            return GameProfile(
                slug=slug,
                game_name=game_name,
                key_description=raw.get("key_description", ""),
                goal=raw.get("goal", ""),
                notes=raw.get("notes", ""),
                path=yaml_path,
            )
    return None


def list_game_profiles(profiles_dir: Path | None = None) -> list[GameProfile]:
    root = profiles_dir or default_profiles_dir()
    if not root.exists():
        return []
    profiles: list[GameProfile] = []
    for yaml_path in sorted(root.glob("*.yaml")):
        raw = _parse_simple_yaml(yaml_path.read_text(encoding="utf-8"))
        slug = raw.get("slug") or yaml_path.stem
        profiles.append(
            GameProfile(
                slug=slug,
                game_name=raw.get("game_name") or slug,
                key_description=raw.get("key_description", ""),
                goal=raw.get("goal", ""),
                notes=raw.get("notes", ""),
                path=yaml_path,
            )
        )
    return profiles
