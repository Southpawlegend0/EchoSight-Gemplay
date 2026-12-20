"""Pure-Python canonical key vocabulary and Lumine 2 alias mapping.

Intentionally free of ``ctypes``, ``user32``, or OS signal-handler side effects so
dataset formatting, validation (`parse_action_token(strict=True)`), and Colab/Linux
training scripts can import key definitions anywhere.

Delimiter note: EchoSight spells out ``Semicolon`` (never literal ``;``), so ``;``
remains 100% collision-free as the action-token sub-tick delimiter.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeySpec:
    name: str
    vk: int
    scancode: int = 0
    extended: bool = False
    is_mouse: bool = False


# Ordered canonical ANSI key set (keeps token ordering deterministic across ticks; F9/F10 reserved)
TRACKED_KEYS: tuple[KeySpec, ...] = (
    # Mouse buttons
    KeySpec("LMB", 0x01, is_mouse=True),
    KeySpec("RMB", 0x02, is_mouse=True),
    KeySpec("MMB", 0x04, is_mouse=True),
    KeySpec("X1", 0x05, is_mouse=True),
    KeySpec("X2", 0x06, is_mouse=True),
    # Modifiers & control keys
    KeySpec("Shift", 0xA0, scancode=0x2A),       # Left Shift
    KeySpec("RShift", 0xA1, scancode=0x36),
    KeySpec("Ctrl", 0xA2, scancode=0x1D),        # Left Ctrl
    KeySpec("RCtrl", 0xA3, scancode=0x1D, extended=True),
    KeySpec("Alt", 0xA4, scancode=0x38),         # Left Alt
    KeySpec("RAlt", 0xA5, scancode=0x38, extended=True),
    KeySpec("CapsLock", 0x14, scancode=0x3A),
    KeySpec("Space", 0x20, scancode=0x39),
    KeySpec("Tab", 0x09, scancode=0x0F),
    KeySpec("Esc", 0x1B, scancode=0x01),
    KeySpec("Enter", 0x0D, scancode=0x1C),
    KeySpec("Backspace", 0x08, scancode=0x0E),
    # Movement & letters
    KeySpec("W", 0x57, scancode=0x11),
    KeySpec("A", 0x41, scancode=0x1E),
    KeySpec("S", 0x53, scancode=0x1F),
    KeySpec("D", 0x44, scancode=0x20),
    KeySpec("E", 0x45, scancode=0x12),
    KeySpec("F", 0x46, scancode=0x21),
    KeySpec("Q", 0x51, scancode=0x10),
    KeySpec("R", 0x52, scancode=0x13),
    KeySpec("T", 0x54, scancode=0x14),
    KeySpec("G", 0x47, scancode=0x22),
    KeySpec("C", 0x43, scancode=0x2E),
    KeySpec("V", 0x56, scancode=0x2F),
    KeySpec("X", 0x58, scancode=0x2D),
    KeySpec("Z", 0x5A, scancode=0x2C),
    KeySpec("I", 0x49, scancode=0x17),
    KeySpec("M", 0x4D, scancode=0x32),
    KeySpec("B", 0x42, scancode=0x30),
    KeySpec("H", 0x48, scancode=0x23),
    KeySpec("J", 0x4A, scancode=0x24),
    KeySpec("K", 0x4B, scancode=0x25),
    KeySpec("L", 0x4C, scancode=0x26),
    KeySpec("N", 0x4E, scancode=0x31),
    KeySpec("O", 0x4F, scancode=0x18),
    KeySpec("P", 0x50, scancode=0x19),
    KeySpec("U", 0x55, scancode=0x16),
    KeySpec("Y", 0x59, scancode=0x15),
    # Hotbar digits
    KeySpec("1", 0x31, scancode=0x02),
    KeySpec("2", 0x32, scancode=0x03),
    KeySpec("3", 0x33, scancode=0x04),
    KeySpec("4", 0x34, scancode=0x05),
    KeySpec("5", 0x35, scancode=0x06),
    KeySpec("6", 0x36, scancode=0x07),
    KeySpec("7", 0x37, scancode=0x08),
    KeySpec("8", 0x38, scancode=0x09),
    KeySpec("9", 0x39, scancode=0x0A),
    KeySpec("0", 0x30, scancode=0x0B),
    # Function keys (F9/F10 intentionally excluded — reserved for harness fail-safes)
    KeySpec("F1", 0x70, scancode=0x3B),
    KeySpec("F2", 0x71, scancode=0x3C),
    KeySpec("F3", 0x72, scancode=0x3D),
    KeySpec("F4", 0x73, scancode=0x3E),
    KeySpec("F5", 0x74, scancode=0x3F),
    KeySpec("F6", 0x75, scancode=0x40),
    KeySpec("F7", 0x76, scancode=0x41),
    KeySpec("F8", 0x77, scancode=0x42),
    KeySpec("F11", 0x7A, scancode=0x57),
    KeySpec("F12", 0x7B, scancode=0x58),
    # Punctuation & symbols
    KeySpec("Grave", 0xC0, scancode=0x29),
    KeySpec("Minus", 0xBD, scancode=0x0C),
    KeySpec("Equal", 0xBB, scancode=0x0D),
    KeySpec("LBracket", 0xDB, scancode=0x1A),
    KeySpec("RBracket", 0xDD, scancode=0x1B),
    KeySpec("Backslash", 0xDC, scancode=0x2B),
    KeySpec("Semicolon", 0xBA, scancode=0x27),
    KeySpec("Apostrophe", 0xDE, scancode=0x28),
    KeySpec("Comma", 0xBC, scancode=0x33),
    KeySpec("Period", 0xBE, scancode=0x34),
    KeySpec("Slash", 0xBF, scancode=0x35),
    # Navigation & arrow keys (extended scan codes)
    KeySpec("Up", 0x26, scancode=0x48, extended=True),
    KeySpec("Down", 0x28, scancode=0x50, extended=True),
    KeySpec("Left", 0x25, scancode=0x4B, extended=True),
    KeySpec("Right", 0x27, scancode=0x4D, extended=True),
    KeySpec("Insert", 0x2D, scancode=0x52, extended=True),
    KeySpec("Delete", 0x2E, scancode=0x53, extended=True),
    KeySpec("Home", 0x24, scancode=0x47, extended=True),
    KeySpec("End", 0x23, scancode=0x4F, extended=True),
    KeySpec("PageUp", 0x21, scancode=0x49, extended=True),
    KeySpec("PageDown", 0x22, scancode=0x51, extended=True),
    # Numpad keys
    KeySpec("Num0", 0x60, scancode=0x52),
    KeySpec("Num1", 0x61, scancode=0x4F),
    KeySpec("Num2", 0x62, scancode=0x50),
    KeySpec("Num3", 0x63, scancode=0x51),
    KeySpec("Num4", 0x64, scancode=0x4B),
    KeySpec("Num5", 0x65, scancode=0x4C),
    KeySpec("Num6", 0x66, scancode=0x4D),
    KeySpec("Num7", 0x67, scancode=0x47),
    KeySpec("Num8", 0x68, scancode=0x48),
    KeySpec("Num9", 0x69, scancode=0x49),
    KeySpec("NumMultiply", 0x6A, scancode=0x37),
    KeySpec("NumAdd", 0x6B, scancode=0x4E),
    KeySpec("NumSubtract", 0x6D, scancode=0x4A),
    KeySpec("NumDecimal", 0x6E, scancode=0x53),
    KeySpec("NumDivide", 0x6F, scancode=0x35, extended=True),
)

KEY_BY_NAME: dict[str, KeySpec] = {spec.name: spec for spec in TRACKED_KEYS}
KEY_BY_VK: dict[int, KeySpec] = {spec.vk: spec for spec in TRACKED_KEYS}

# Bidirectional alias map between Lumine 2 (arXiv:2612.02332) 85-key vocab and EchoSight canonical names
LUMINE2_TO_ECHOSIGHT: dict[str, str] = {
    "LB": "LMB",
    "RB": "RMB",
    "MB": "MMB",
    "LShift": "Shift",
    "LCtrl": "Ctrl",
    "LAlt": "Alt",
    "Escape": "Esc",
    "Return": "Enter",
    "Zero": "0",
    "One": "1",
    "Two": "2",
    "Three": "3",
    "Four": "4",
    "Five": "5",
    "Six": "6",
    "Seven": "7",
    "Eight": "8",
    "Nine": "9",
    ";": "Semicolon",
    "'": "Apostrophe",
    ",": "Comma",
    ".": "Period",
    "/": "Slash",
    "\\": "Backslash",
    "[": "LBracket",
    "]": "RBracket",
    "-": "Minus",
    "=": "Equal",
    "`": "Grave",
}

ECHOSIGHT_TO_LUMINE2: dict[str, str] = {v: k for k, v in LUMINE2_TO_ECHOSIGHT.items()}


def normalize_key_name(name: str) -> str | None:
    """Resolve an EchoSight canonical key name or Lumine 2 alias to EchoSight canonical spelling."""
    cleaned = name.strip()
    if not cleaned:
        return None
    if cleaned in KEY_BY_NAME:
        return cleaned
    mapped = LUMINE2_TO_ECHOSIGHT.get(cleaned)
    if mapped and mapped in KEY_BY_NAME:
        return mapped
    # Case-insensitive fallback
    low = cleaned.lower()
    for spec in TRACKED_KEYS:
        if spec.name.lower() == low:
            return spec.name
    for l2_key, es_key in LUMINE2_TO_ECHOSIGHT.items():
        if l2_key.lower() == low:
            return es_key
    return None
