"""Per-script shaping stress samples for proof sheets and rendering QA.

Each list mixes everyday words with conjunct/matra-heavy stress strings —
the sequences most likely to expose broken shaping (plan.md Phase 2 QA gate).
"""

SAMPLES: dict[str, list[str]] = {
    "latin": ["The quick brown fox", "Sphinx of black quartz", "Vexing wizards jump"],
    "devanagari": ["क्षत्रिय ज्ञान", "द्वितीय प्रकृति", "कि की कु कू कृ कों"],
    "bengali": ["বিশ্ববিদ্যালয়", "জ্ঞান সংস্কৃতি", "ক্ষ ত্র জ্ঞ শ্রু"],
    "gurmukhi": ["ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ਸੱਭਿਆਚਾਰ ਗਿਆਨ", "ਪ੍ਰਬੰਧ ਸ੍ਵਰ"],
    "gujarati": ["વિશ્વવિદ્યાલય", "જ્ઞાન સંસ્કૃતિ", "ક્ષ ત્ર દ્વ શ્રી"],
    "odia": ["ବିଶ୍ୱବିଦ୍ୟାଳୟ", "ଜ୍ଞାନ ସଂସ୍କୃତି", "କ୍ଷ ନ୍ତ୍ର ସ୍ତ୍ର"],
    "tamil": ["பல்கலைக்கழகம்", "தொழில்நுட்பம்", "ஸ்ரீ க்ஷ ஜ்ஞ"],
    "telugu": ["విశ్వవిద్యాలయం", "జ్ఞానం సంస్కృతి", "క్ష త్ర స్త్రీ"],
    "kannada": ["ವಿಶ್ವವಿದ್ಯಾಲಯ", "ಜ್ಞಾನ ಸಂಸ್ಕೃತಿ", "ಕ್ಷ ತ್ರ ಸ್ತ್ರೀ"],
    "malayalam": ["സർവ്വകലാശാല", "ജ്ഞാനം സംസ്കാരം", "ക്ഷ ന്റ സ്ത്രീ"],
    "perso_arabic": ["جامعہ تہذیب", "علم و ادب", "تخلیقی صلاحیت"],
    "ol_chiki": ["ᱚᱞ ᱪᱤᱠᱤ", "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ"],
    "meetei_mayek": ["ꯃꯤꯇꯩ ꯃꯌꯦꯛ", "ꯏꯝꯐꯥꯜ ꯃꯅꯤꯄꯨꯔ"],
    "syloti_nagri": ["ꠍꠤꠟꠐꠤ ꠘꠣꠉꠞꠤ", "ꠛꠣꠋꠟꠣꠖꠦꠡꠞ ꠝꠣꠔ", "ꠢꠤꠡꠣꠛꠦ ꠟꠣꠉꠤ"],
}

RTL_SCRIPTS = {"perso_arabic"}
