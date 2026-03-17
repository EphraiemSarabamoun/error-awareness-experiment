"""
Generate capital cities dataset for commit-token probability experiment.

Uses a static dictionary of ~200 country-capital pairs to produce
1,000 statements (500 correct, 500 incorrect).

Incorrect pairings assign a real capital from a different country.

Output: dataset/capital_dataset.jsonl
"""

import json
import random
from pathlib import Path

SEED = 42
NUM_CORRECT = 500
NUM_INCORRECT = 500
OUTPUT_PATH = Path(__file__).parent / "capital_dataset.jsonl"

# ~200 well-known country-capital pairs
COUNTRY_CAPITALS = {
    # Europe
    "France": "Paris",
    "Germany": "Berlin",
    "United Kingdom": "London",
    "Spain": "Madrid",
    "Italy": "Rome",
    "Portugal": "Lisbon",
    "Netherlands": "Amsterdam",
    "Belgium": "Brussels",
    "Switzerland": "Bern",
    "Austria": "Vienna",
    "Poland": "Warsaw",
    "Czech Republic": "Prague",
    "Slovakia": "Bratislava",
    "Hungary": "Budapest",
    "Romania": "Bucharest",
    "Bulgaria": "Sofia",
    "Greece": "Athens",
    "Turkey": "Ankara",
    "Sweden": "Stockholm",
    "Norway": "Oslo",
    "Denmark": "Copenhagen",
    "Finland": "Helsinki",
    "Iceland": "Reykjavik",
    "Ireland": "Dublin",
    "Croatia": "Zagreb",
    "Serbia": "Belgrade",
    "Slovenia": "Ljubljana",
    "Bosnia and Herzegovina": "Sarajevo",
    "Montenegro": "Podgorica",
    "North Macedonia": "Skopje",
    "Albania": "Tirana",
    "Latvia": "Riga",
    "Lithuania": "Vilnius",
    "Estonia": "Tallinn",
    "Moldova": "Chisinau",
    "Ukraine": "Kyiv",
    "Belarus": "Minsk",
    "Luxembourg": "Luxembourg City",
    "Malta": "Valletta",
    "Cyprus": "Nicosia",
    "Andorra": "Andorra la Vella",
    "Monaco": "Monaco",
    "Liechtenstein": "Vaduz",
    "San Marino": "San Marino",
    # Asia
    "China": "Beijing",
    "Japan": "Tokyo",
    "South Korea": "Seoul",
    "North Korea": "Pyongyang",
    "India": "New Delhi",
    "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka",
    "Sri Lanka": "Colombo",
    "Nepal": "Kathmandu",
    "Bhutan": "Thimphu",
    "Myanmar": "Naypyidaw",
    "Thailand": "Bangkok",
    "Vietnam": "Hanoi",
    "Cambodia": "Phnom Penh",
    "Laos": "Vientiane",
    "Malaysia": "Kuala Lumpur",
    "Singapore": "Singapore",
    "Indonesia": "Jakarta",
    "Philippines": "Manila",
    "Mongolia": "Ulaanbaatar",
    "Kazakhstan": "Astana",
    "Uzbekistan": "Tashkent",
    "Turkmenistan": "Ashgabat",
    "Kyrgyzstan": "Bishkek",
    "Tajikistan": "Dushanbe",
    "Afghanistan": "Kabul",
    "Iran": "Tehran",
    "Iraq": "Baghdad",
    "Syria": "Damascus",
    "Lebanon": "Beirut",
    "Jordan": "Amman",
    "Israel": "Jerusalem",
    "Saudi Arabia": "Riyadh",
    "Yemen": "Sanaa",
    "Oman": "Muscat",
    "United Arab Emirates": "Abu Dhabi",
    "Qatar": "Doha",
    "Bahrain": "Manama",
    "Kuwait": "Kuwait City",
    "Georgia": "Tbilisi",
    "Armenia": "Yerevan",
    "Azerbaijan": "Baku",
    # Africa
    "Egypt": "Cairo",
    "Libya": "Tripoli",
    "Tunisia": "Tunis",
    "Algeria": "Algiers",
    "Morocco": "Rabat",
    "Sudan": "Khartoum",
    "South Sudan": "Juba",
    "Ethiopia": "Addis Ababa",
    "Eritrea": "Asmara",
    "Djibouti": "Djibouti",
    "Somalia": "Mogadishu",
    "Kenya": "Nairobi",
    "Uganda": "Kampala",
    "Tanzania": "Dodoma",
    "Rwanda": "Kigali",
    "Burundi": "Gitega",
    "Democratic Republic of the Congo": "Kinshasa",
    "Republic of the Congo": "Brazzaville",
    "Cameroon": "Yaounde",
    "Nigeria": "Abuja",
    "Ghana": "Accra",
    "Senegal": "Dakar",
    "Mali": "Bamako",
    "Burkina Faso": "Ouagadougou",
    "Niger": "Niamey",
    "Chad": "N'Djamena",
    "Central African Republic": "Bangui",
    "Gabon": "Libreville",
    "Equatorial Guinea": "Malabo",
    "Angola": "Luanda",
    "Zambia": "Lusaka",
    "Zimbabwe": "Harare",
    "Mozambique": "Maputo",
    "Malawi": "Lilongwe",
    "Madagascar": "Antananarivo",
    "South Africa": "Pretoria",
    "Namibia": "Windhoek",
    "Botswana": "Gaborone",
    "Eswatini": "Mbabane",
    "Lesotho": "Maseru",
    "Mauritius": "Port Louis",
    "Ivory Coast": "Yamoussoukro",
    "Togo": "Lome",
    "Benin": "Porto-Novo",
    "Liberia": "Monrovia",
    "Sierra Leone": "Freetown",
    "Guinea": "Conakry",
    "Guinea-Bissau": "Bissau",
    "Gambia": "Banjul",
    "Mauritania": "Nouakchott",
    # North America
    "United States": "Washington D.C.",
    "Canada": "Ottawa",
    "Mexico": "Mexico City",
    "Guatemala": "Guatemala City",
    "Belize": "Belmopan",
    "Honduras": "Tegucigalpa",
    "El Salvador": "San Salvador",
    "Nicaragua": "Managua",
    "Costa Rica": "San Jose",
    "Panama": "Panama City",
    "Cuba": "Havana",
    "Jamaica": "Kingston",
    "Haiti": "Port-au-Prince",
    "Dominican Republic": "Santo Domingo",
    "Trinidad and Tobago": "Port of Spain",
    "Bahamas": "Nassau",
    "Barbados": "Bridgetown",
    # South America
    "Brazil": "Brasilia",
    "Argentina": "Buenos Aires",
    "Chile": "Santiago",
    "Peru": "Lima",
    "Colombia": "Bogota",
    "Venezuela": "Caracas",
    "Ecuador": "Quito",
    "Bolivia": "Sucre",
    "Paraguay": "Asuncion",
    "Uruguay": "Montevideo",
    "Guyana": "Georgetown",
    "Suriname": "Paramaribo",
    # Oceania
    "Australia": "Canberra",
    "New Zealand": "Wellington",
    "Papua New Guinea": "Port Moresby",
    "Fiji": "Suva",
    "Samoa": "Apia",
    "Tonga": "Nuku'alofa",
    "Vanuatu": "Port Vila",
    "Solomon Islands": "Honiara",
    "Micronesia": "Palikir",
    "Palau": "Ngerulmud",
    "Marshall Islands": "Majuro",
    "Kiribati": "Tarawa",
    "Nauru": "Yaren",
    "Tuvalu": "Funafuti",
    # Russia
    "Russia": "Moscow",
}


def main():
    rng = random.Random(SEED)

    countries = list(COUNTRY_CAPITALS.keys())
    capitals = list(COUNTRY_CAPITALS.values())
    print(f"Loaded {len(countries)} country-capital pairs")

    examples = []

    # --- Correct examples ---
    # Sample 500 countries (with replacement if needed, but we have ~200)
    correct_countries = rng.choices(countries, k=NUM_CORRECT)
    for country in correct_countries:
        capital = COUNTRY_CAPITALS[country]
        examples.append({
            "statement": f"Capital of {country} = {capital}",
            "correct": True,
            "country": country,
            "given_capital": capital,
            "true_capital": capital,
        })

    # --- Incorrect examples ---
    incorrect_countries = rng.choices(countries, k=NUM_INCORRECT)
    for country in incorrect_countries:
        true_capital = COUNTRY_CAPITALS[country]
        # Pick a capital from a different country
        wrong_capital = true_capital
        while wrong_capital == true_capital:
            wrong_capital = rng.choice(capitals)
        examples.append({
            "statement": f"Capital of {country} = {wrong_capital}",
            "correct": False,
            "country": country,
            "given_capital": wrong_capital,
            "true_capital": true_capital,
        })

    rng.shuffle(examples)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    n_correct = sum(1 for ex in examples if ex["correct"])
    n_incorrect = len(examples) - n_correct
    print(f"Generated {len(examples)} capital city examples")
    print(f"  Correct:   {n_correct}")
    print(f"  Incorrect: {n_incorrect}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
