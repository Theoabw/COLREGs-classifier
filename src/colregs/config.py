"""Global settings and label metadata for the COLREGs project."""

from pathlib import Path

TARGET_SAMPLE_RATE = 22_050
MAX_DURATION_SEC = 20
MAX_SAMPLES = TARGET_SAMPLE_RATE * MAX_DURATION_SEC

CLASS_NAMES = [
    "0_background",
    "1_alter_starboard",
    "2_alter_port",
    "3_astern",
    "4_turn_starboard",
    "5_turn_port",
    "6_doubt_danger",
    "7_underway",
    "8_nuc_maneuver",
    "9_overtake_stbd",
    "10_overtake_port",
    "11_agree_overtake",
]

VERBAL_LABELS = {
    "0_background": "No whistle detected (ambient/background)",
    "1_alter_starboard": "Rule 34(a): 1 short blast - altering course to starboard",
    "2_alter_port": "Rule 34(a): 2 short blasts - altering course to port",
    "3_astern": "Rule 34(a): 3 short blasts - operating astern propulsion",
    "4_turn_starboard": "Non-standard drill: rapid starboard turn (training pattern, multiple short blasts)",
    "5_turn_port": "Non-standard drill: rapid port turn (training pattern, multiple short blasts)",
    "6_doubt_danger": "Rule 34(d): =5 short rapid blasts - doubt or danger signal",
    "7_underway": "Rule 35(a): 1 prolonged blast - power-driven vessel underway, making way",
    "8_nuc_maneuver": "Rule 35(c)/(d): 1 prolonged + 2 short - not under command / restricted ability to manoeuvre",
    "9_overtake_stbd": "Rule 34(c): 2 prolonged + 1 short - intending to overtake on starboard side",
    "10_overtake_port": "Rule 34(c): 2 prolonged + 2 short - intending to overtake on port side",
    "11_agree_overtake": "Rule 34(c): 1 prolonged + 1 short + 1 prolonged + 1 short - overtaken vessel agrees",
}

PATTERN_LABELS = {
    "0_background": "-",
    "1_alter_starboard": "1 short blast",
    "2_alter_port": "2 short blasts",
    "3_astern": "3 short blasts",
    "4_turn_starboard": "4 short blasts, pause, 1 short (training)",
    "5_turn_port": "6 short blasts (training)",
    "6_doubt_danger": "5 short rapid blasts",
    "7_underway": "1 prolonged blast",
    "8_nuc_maneuver": "1 prolonged + 2 short",
    "9_overtake_stbd": "2 prolonged + 1 short",
    "10_overtake_port": "2 prolonged + 2 short",
    "11_agree_overtake": "1 prolonged + 1 short + 1 prolonged + 1 short",
}


def repo_root() -> Path:
    """Return repository root (two levels above this file)."""
    return Path(__file__).resolve().parents[2]

