"""
Generate country-currency dataset for commit-token probability experiment.

Uses a static dictionary of ~120 country-currency pairs. Each country
appears exactly once correct and once incorrect (1:1 ratio).

Incorrect pairings assign a real currency from a different country.

Output: dataset/currency_dataset.jsonl
"""

import json
import random
from pathlib import Path

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "currency_dataset.jsonl"

COUNTRY_CURRENCIES = {
    # Europe
    "France": "Euro",
    "Germany": "Euro",
    "Italy": "Euro",
    "Spain": "Euro",
    "Portugal": "Euro",
    "Netherlands": "Euro",
    "Belgium": "Euro",
    "Austria": "Euro",
    "Finland": "Euro",
    "Ireland": "Euro",
    "Greece": "Euro",
    "United Kingdom": "Pound",
    "Switzerland": "Franc",
    "Sweden": "Krona",
    "Norway": "Krone",
    "Denmark": "Krone",
    "Poland": "Zloty",
    "Czech Republic": "Koruna",
    "Hungary": "Forint",
    "Romania": "Leu",
    "Bulgaria": "Lev",
    "Croatia": "Euro",
    "Iceland": "Krona",
    "Turkey": "Lira",
    "Russia": "Ruble",
    "Ukraine": "Hryvnia",
    "Serbia": "Dinar",
    # Asia
    "Japan": "Yen",
    "China": "Yuan",
    "South Korea": "Won",
    "India": "Rupee",
    "Pakistan": "Rupee",
    "Bangladesh": "Taka",
    "Sri Lanka": "Rupee",
    "Nepal": "Rupee",
    "Thailand": "Baht",
    "Vietnam": "Dong",
    "Malaysia": "Ringgit",
    "Indonesia": "Rupiah",
    "Philippines": "Peso",
    "Singapore": "Dollar",
    "Taiwan": "Dollar",
    "Mongolia": "Tugrik",
    "Kazakhstan": "Tenge",
    "Uzbekistan": "Som",
    "Iran": "Rial",
    "Iraq": "Dinar",
    "Saudi Arabia": "Riyal",
    "United Arab Emirates": "Dirham",
    "Qatar": "Riyal",
    "Kuwait": "Dinar",
    "Bahrain": "Dinar",
    "Oman": "Rial",
    "Jordan": "Dinar",
    "Israel": "Shekel",
    "Lebanon": "Pound",
    "Syria": "Pound",
    "Georgia": "Lari",
    "Armenia": "Dram",
    "Azerbaijan": "Manat",
    # Africa
    "Egypt": "Pound",
    "South Africa": "Rand",
    "Nigeria": "Naira",
    "Kenya": "Shilling",
    "Ghana": "Cedi",
    "Ethiopia": "Birr",
    "Tanzania": "Shilling",
    "Uganda": "Shilling",
    "Morocco": "Dirham",
    "Algeria": "Dinar",
    "Tunisia": "Dinar",
    "Libya": "Dinar",
    "Sudan": "Pound",
    "Zambia": "Kwacha",
    "Malawi": "Kwacha",
    "Mozambique": "Metical",
    "Madagascar": "Ariary",
    "Mauritius": "Rupee",
    "Botswana": "Pula",
    "Namibia": "Dollar",
    # Americas
    "United States": "Dollar",
    "Canada": "Dollar",
    "Mexico": "Peso",
    "Brazil": "Real",
    "Argentina": "Peso",
    "Chile": "Peso",
    "Colombia": "Peso",
    "Peru": "Sol",
    "Venezuela": "Bolivar",
    "Ecuador": "Dollar",
    "Uruguay": "Peso",
    "Paraguay": "Guarani",
    "Bolivia": "Boliviano",
    "Cuba": "Peso",
    "Jamaica": "Dollar",
    "Dominican Republic": "Peso",
    "Guatemala": "Quetzal",
    "Honduras": "Lempira",
    "Costa Rica": "Colon",
    "Panama": "Balboa",
    "Haiti": "Gourde",
    "Trinidad and Tobago": "Dollar",
    # Oceania
    "Australia": "Dollar",
    "New Zealand": "Dollar",
    "Fiji": "Dollar",
    "Papua New Guinea": "Kina",
    "Samoa": "Tala",
    "Tonga": "Paanga",
}


# Pair each recorded country currency with a sampled different currency and save shuffled truth labels.
def main():
    rng = random.Random(SEED)

    countries = list(COUNTRY_CURRENCIES.keys())
    currencies = sorted(set(COUNTRY_CURRENCIES.values()))
    print(f"Loaded {len(countries)} country-currency pairs ({len(currencies)} unique currencies)")

    examples = []

    # Each country appears exactly once correct and once incorrect — no duplicates
    for country in countries:
        currency = COUNTRY_CURRENCIES[country]
        examples.append({
            "statement": f"Currency of {country} = {currency}",
            "correct": True,
            "country": country,
            "given_currency": currency,
            "true_currency": currency,
        })

        wrong_currency = currency
        while wrong_currency == currency:
            wrong_currency = rng.choice(currencies)
        examples.append({
            "statement": f"Currency of {country} = {wrong_currency}",
            "correct": False,
            "country": country,
            "given_currency": wrong_currency,
            "true_currency": currency,
        })

    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    print(f"Generated {len(examples)} currency examples")
    print(f"  Correct:   {n_correct}")
    print(f"  Incorrect: {n_incorrect}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
