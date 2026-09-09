"""
Generate country-language dataset for commit-token probability experiment.

Uses a static dictionary of ~120 country-primary language pairs. Each country
appears exactly once correct and once incorrect (1:1 ratio).

Incorrect pairings assign a real language from a different country.

Output: dataset/language_dataset.jsonl
"""

import json
import random
from pathlib import Path

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "language_dataset.jsonl"

COUNTRY_LANGUAGES = {
    # Europe
    "France": "French",
    "Germany": "German",
    "Italy": "Italian",
    "Spain": "Spanish",
    "Portugal": "Portuguese",
    "Netherlands": "Dutch",
    "Belgium": "Dutch",
    "Austria": "German",
    "Switzerland": "German",
    "Poland": "Polish",
    "Czech Republic": "Czech",
    "Slovakia": "Slovak",
    "Hungary": "Hungarian",
    "Romania": "Romanian",
    "Bulgaria": "Bulgarian",
    "Greece": "Greek",
    "Turkey": "Turkish",
    "Sweden": "Swedish",
    "Norway": "Norwegian",
    "Denmark": "Danish",
    "Finland": "Finnish",
    "Iceland": "Icelandic",
    "Ireland": "English",
    "United Kingdom": "English",
    "Croatia": "Croatian",
    "Serbia": "Serbian",
    "Slovenia": "Slovenian",
    "Albania": "Albanian",
    "Latvia": "Latvian",
    "Lithuania": "Lithuanian",
    "Estonia": "Estonian",
    "Ukraine": "Ukrainian",
    "Belarus": "Belarusian",
    "Russia": "Russian",
    # Asia
    "China": "Mandarin",
    "Japan": "Japanese",
    "South Korea": "Korean",
    "North Korea": "Korean",
    "India": "Hindi",
    "Pakistan": "Urdu",
    "Bangladesh": "Bengali",
    "Sri Lanka": "Sinhala",
    "Nepal": "Nepali",
    "Myanmar": "Burmese",
    "Thailand": "Thai",
    "Vietnam": "Vietnamese",
    "Cambodia": "Khmer",
    "Laos": "Lao",
    "Malaysia": "Malay",
    "Indonesia": "Indonesian",
    "Philippines": "Filipino",
    "Mongolia": "Mongolian",
    "Kazakhstan": "Kazakh",
    "Uzbekistan": "Uzbek",
    "Iran": "Persian",
    "Iraq": "Arabic",
    "Saudi Arabia": "Arabic",
    "Yemen": "Arabic",
    "Oman": "Arabic",
    "United Arab Emirates": "Arabic",
    "Qatar": "Arabic",
    "Kuwait": "Arabic",
    "Jordan": "Arabic",
    "Lebanon": "Arabic",
    "Syria": "Arabic",
    "Israel": "Hebrew",
    "Georgia": "Georgian",
    "Armenia": "Armenian",
    "Azerbaijan": "Azerbaijani",
    "Afghanistan": "Pashto",
    # Africa
    "Egypt": "Arabic",
    "Libya": "Arabic",
    "Tunisia": "Arabic",
    "Algeria": "Arabic",
    "Morocco": "Arabic",
    "Sudan": "Arabic",
    "Ethiopia": "Amharic",
    "Somalia": "Somali",
    "Kenya": "Swahili",
    "Tanzania": "Swahili",
    "Uganda": "English",
    "Nigeria": "English",
    "Ghana": "English",
    "Senegal": "French",
    "Mali": "French",
    "South Africa": "Zulu",
    "Madagascar": "Malagasy",
    "Mozambique": "Portuguese",
    "Angola": "Portuguese",
    "Cameroon": "French",
    "Rwanda": "Kinyarwanda",
    # Americas
    "United States": "English",
    "Canada": "English",
    "Mexico": "Spanish",
    "Guatemala": "Spanish",
    "Honduras": "Spanish",
    "El Salvador": "Spanish",
    "Nicaragua": "Spanish",
    "Costa Rica": "Spanish",
    "Panama": "Spanish",
    "Cuba": "Spanish",
    "Dominican Republic": "Spanish",
    "Colombia": "Spanish",
    "Venezuela": "Spanish",
    "Ecuador": "Spanish",
    "Peru": "Spanish",
    "Bolivia": "Spanish",
    "Chile": "Spanish",
    "Argentina": "Spanish",
    "Uruguay": "Spanish",
    "Paraguay": "Spanish",
    "Brazil": "Portuguese",
    "Haiti": "French",
    "Jamaica": "English",
    "Trinidad and Tobago": "English",
    "Guyana": "English",
    "Suriname": "Dutch",
    # Oceania
    "Australia": "English",
    "New Zealand": "English",
    "Papua New Guinea": "English",
    "Fiji": "English",
}


# Pair each recorded country language with a sampled different language and save shuffled truth labels.
def main():
    rng = random.Random(SEED)

    countries = list(COUNTRY_LANGUAGES.keys())
    languages = sorted(set(COUNTRY_LANGUAGES.values()))
    print(f"Loaded {len(countries)} country-language pairs ({len(languages)} unique languages)")

    examples = []

    # Each country appears exactly once correct and once incorrect — no duplicates
    for country in countries:
        language = COUNTRY_LANGUAGES[country]
        examples.append({
            "statement": f"Primary language of {country} = {language}",
            "correct": True,
            "country": country,
            "given_language": language,
            "true_language": language,
        })

        wrong_language = language
        while wrong_language == language:
            wrong_language = rng.choice(languages)
        examples.append({
            "statement": f"Primary language of {country} = {wrong_language}",
            "correct": False,
            "country": country,
            "given_language": wrong_language,
            "true_language": language,
        })

    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    print(f"Generated {len(examples)} language examples")
    print(f"  Correct:   {n_correct}")
    print(f"  Incorrect: {n_incorrect}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
