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

    def format_prompt_block(self, *, include_goal: bool = True) -> str:
        """Render the Lumine-2-style <game_name> / <key_description> / <goal> context block (XML-escaped)."""
        lines = [
            f"<game_name>{_xml_escape(self.game_name)}</game_name>",
            f"<key_description>\n{_xml_escape(self.key_description.strip())}\n</key_description>",
        ]
        if include_goal and self.goal.strip():
            lines.append(f"<goal>{_xml_escape(self.goal.strip())}</goal>")
        return "\n".join(lines)


def build_stateful_zone_a_prompt(
    profile: GameProfile | None,
    fallback_game: str = "Palworld",
    *,
    include_zeroshot_examples: bool = False,
    include_goal: bool = True,
) -> str:
    """Build the canonical Zone A system prompt shared by `format_dataset.py` and live `agent_service.py`.

    Uses a compact GameProfile (`<game_name>`, `<key_description>`, optional `<goal>`) + 1-line
    contract (~110-160 tokens) so fine-tuned SWA runs have exact byte-for-byte train<->inference
    parity across multiple games without wasting KV slots on zero-shot examples.
    Pass `include_zeroshot_examples=True` strictly for untuned base-model zero-shot testing.
    """
    if profile is not None:
        game_block = profile.format_prompt_block(include_goal=include_goal)
        game_name = profile.game_name
    else:
        game_block = f"<game_name>{_xml_escape(fallback_game)}</game_name>"
        game_name = fallback_game

    base = (
        "<|think|>\n"
        f"You are EchoSight, an autonomous single-player {game_name} agent running at ~5 Hz.\n"
        f"{game_block}\n"
        "Each turn provides one game frame, 200 ms of audio, and status header [THREAT CTRL CUR AUD THINK].\n"
        "Output ONLY ONE line:\n"
        "<T0..T4> <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>"
    )
    if not include_zeroshot_examples:
        return base

    return (
        base
        + "\n"
        "Header legend:\n"
        "  THREAT: T0=calm, T1=alert, T2=recovering, T3=combat, T4=taking damage, T?=unknown\n"
        "  CTRL: OK, STALL, LOOP_WARN, RECOVERY_1, MENU_STUCK, LOADING\n"
        "  CUR: LOCK=3D camera, FREE=menu cursor (sonar ring painted on cursor), ?=unknown\n"
        "  AUD: L0..9/R0..9 stereo energy, SPK_L/R/C onset spike, N=silence, ?=unknown\n"
        "Rules:\n"
        "- dX, dY are relative mouse pixels for the next 200 ms (+X right, +Y down; 0 steady, "
        "±15 small turn, ±60 fast turn). dZ is scroll wheel notches (-1, 0, or 1).\n"
        "- k1..k6 are six 33 ms held-key snapshots separated by semicolons. Use `None` if no keys "
        "are held. Valid key names include: W A S D Space Shift C E F Q R B Tab M V 1 2 3 LMB RMB.\n"
        "- If you seem stuck against a wall or object, turn left/right (dX = ±70) and jump (Space).\n"
        "Examples:\n"
        "T0 <|action_start|> 0 0 0 ; W ; W ; W ; W ; W ; W <|action_end|>\n"
        "T0 <|action_start|> 25 0 0 ; W Shift ; W Shift ; W ; LMB ; LMB ; None <|action_end|>\n"
        "T3 <|action_start|> -35 5 0 ; A Shift ; A ; Space ; RMB ; LMB ; LMB <|action_end|>"
    )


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
