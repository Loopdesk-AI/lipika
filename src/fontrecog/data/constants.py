"""Shared constants for the Indic font corpus (Phase 1).

Script systems for v1 (plan.md §1.1): 12 core systems covering the 22
scheduled languages. Heritage scripts deferred to v1.1 (Q17).
"""

# Google Fonts subset tag -> canonical script key used across the project.
TARGET_SUBSETS = {
    "devanagari": "devanagari",
    "bengali": "bengali",
    "gurmukhi": "gurmukhi",
    "gujarati": "gujarati",
    "oriya": "odia",
    "tamil": "tamil",
    "telugu": "telugu",
    "kannada": "kannada",
    "malayalam": "malayalam",
    "ol-chiki": "ol_chiki",
    "meetei-mayek": "meetei_mayek",
    # v2.4 corpus sweep 2 (2026-08-12): Sylheti (Syloti Nagri) — syl.wikipedia
    # is live for text pools. Chakma/Lepcha/Limbu/Saurashtra/Newa/Tirhuta
    # deferred: GF hosts single Noto families but no Wikipedia text source.
    "syloti-nagri": "syloti_nagri",
}

# Urdu/Kashmiri/Sindhi use the Arabic subset tag on Google Fonts. Pulling the
# whole "arabic" subset would drag in hundreds of non-Indian Arabic fonts, so
# Perso-Arabic families are selected by explicit allowlist instead.
URDU_FAMILY_ALLOWLIST = {
    "Noto Nastaliq Urdu",
    "Gulzar",
    "Noto Naskh Arabic",  # standard Naskh used for Urdu/Sindhi body text
    # v2.4 sweep 2: Urdu-capable Naskh/Ruqaa/Nastaliq-adjacent faces on GF
    # (SIL + Boutros lineages). Widens perso_arabic from 8 fams. Alkalami,
    # Amiri Quran, Ruwudu were tried and dropped: no Urdu letters (ہ ٹ ڈ ڑ).
    "Amiri",
    "Aref Ruqaa",
    "Aref Ruqaa Ink",
    "Lateef",
    "Harmattan",
    "Rakkas",
    "Markazi Text",
}

# Unicode block ranges per script key, used for cmap coverage verification
# (defect D1: never trust name/metadata alone; verify glyphs exist).
# "latin" (v1.1) is an OOD-rejection class: most corpus fonts carry Latin
# companion glyphs, and real users paste English screenshots. Range covers
# A-Z + a-z only — digits/punct alone must not qualify a font.
SCRIPT_BLOCKS = {
    "latin": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],  # + Devanagari Extended
    "bengali": [(0x0980, 0x09FF)],
    "gurmukhi": [(0x0A00, 0x0A7F)],
    "gujarati": [(0x0A80, 0x0AFF)],
    "odia": [(0x0B00, 0x0B7F)],
    "tamil": [(0x0B80, 0x0BFF)],
    "telugu": [(0x0C00, 0x0C7F)],
    "kannada": [(0x0C80, 0x0CFF)],
    "malayalam": [(0x0D00, 0x0D7F)],
    "perso_arabic": [(0x0600, 0x06FF), (0x0750, 0x077F)],
    "ol_chiki": [(0x1C50, 0x1C7F)],
    "meetei_mayek": [(0xABC0, 0xABFF), (0xAAE0, 0xAAFF)],
    "syloti_nagri": [(0xA800, 0xA82F)],
}

# Minimum number of encoded codepoints inside the block(s) for a font to count
# as genuinely supporting the script (blocks differ in size).
SCRIPT_MIN_CODEPOINTS = {
    "latin": 48,  # near-full A-Z/a-z (52 cps); Indic-only fonts w/ digits fail
    "devanagari": 60,
    "bengali": 60,
    "gurmukhi": 50,
    "gujarati": 60,
    "odia": 60,
    "tamil": 40,
    "telugu": 60,
    "kannada": 60,
    "malayalam": 60,
    "perso_arabic": 60,
    "ol_chiki": 30,
    "meetei_mayek": 30,
    "syloti_nagri": 25,  # block holds ~45 chars total
}

GF_METADATA_URL = "https://fonts.google.com/metadata/fonts"
GF_TREE_URL = "https://api.github.com/repos/google/fonts/git/trees/main?recursive=1"
GF_RAW_BASE = "https://raw.githubusercontent.com/google/fonts/main/"

FONT_FILE_EXTS = (".ttf", ".otf")

# ---------------------------------------------------------------------------
# Phase 2: text corpus sources

# Wikipedia editions sampled per script (running text for train/val pools).
# Assamese rides with Bengali script; Marathi/Nepali with Devanagari; the
# Santali and Manipuri Wikipedias are written in Ol Chiki / Meetei Mayek.
SCRIPT_WIKI_LANGS = {
    "devanagari": ["hi", "mr", "ne"],
    "bengali": ["bn", "as"],
    "gurmukhi": ["pa"],
    "gujarati": ["gu"],
    "odia": ["or"],
    "tamil": ["ta"],
    "telugu": ["te"],
    "kannada": ["kn"],
    "malayalam": ["ml"],
    "perso_arabic": ["ur"],
    "ol_chiki": ["sat"],
    "meetei_mayek": ["mni"],
    "syloti_nagri": ["syl"],
}

# Native digit sets (index == value) for synthetic numeral strings. Real-world
# Indian text freely mixes these with ASCII digits, so pools include both.
SCRIPT_DIGITS = {
    "latin": "0123456789",
    "devanagari": "०१२३४५६७८९",
    "bengali": "০১২৩৪৫৬৭৮৯",
    "gurmukhi": "੦੧੨੩੪੫੬੭੮੯",
    "gujarati": "૦૧૨૩૪૫૬૭૮૯",
    "odia": "୦୧୨୩୪୫୬୭୮୯",
    "tamil": "௦௧௨௩௪௫௬௭௮௯",
    "telugu": "౦౧౨౩౪౫౬౭౮౯",
    "kannada": "೦೧೨೩೪೫೬೭೮೯",
    "malayalam": "൦൧൨൩൪൫൬൭൮൯",
    "perso_arabic": "۰۱۲۳۴۵۶۷۸۹",
    "ol_chiki": "᱐᱑᱒᱓᱔᱕᱖᱗᱘᱙",
    "meetei_mayek": "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹",
    # Syloti Nagri has no native digit block; Sylheti text uses Bengali digits.
    "syloti_nagri": "০১২৩৪৫৬৭৮৯",
}

WIKI_API_URL = "https://{lang}.wikipedia.org/w/api.php"
HTTP_USER_AGENT = (
    "fontrecog-corpus-builder/0.1 (Indic font recognition research; "
    "github.com/anilpai)"
)
