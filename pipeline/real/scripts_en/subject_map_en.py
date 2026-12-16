# -*- coding: utf-8 -*-
"""
英文学科树(SUBJECT_MAP_EN):与中文 scripts_zh/select_seeds_subject.py::SUBJECT_MAP
一一对应(63 学科 / A1 6 大域 / A2 10 域 / A3 63 学科),英文关键词覆盖英文 wiki
categories 实际措辞。供英文种子选取/生题学科契合门控。

英文 wiki categories 多为维基分类措辞(如 "Chemical elements"、"19th-century American
journalists"、"Films..."、"Birds described in 1758"),关键词按此设计。同样按 A3
优先级顺序匹配(首个命中),与中文 classify_subject 对齐。
"""
import re

# (A1_en, A2_en, A3_en, [en_keywords])
# A3_en 英文名与中文 A3 一一对应,用于英文生题 prompt 注入学科契合 + 英文 v1 CSV 类别。
SUBJECT_MAP_EN = [
    # ---- N1 Natural Science ----
    ("N1 Natural Science", "Natural Science", "Mathematics",
     ["mathematic", "geometry", "algebra", "topology", "number theory", "probability", "statistics", "graph theory", "theorem", "equation"]),
    ("N1 Natural Science", "Natural Science", "Physics",
     ["physic", "quantum", "particle", "optics", "mechanics", "electromagnet", "relativity", "thermodynamic", "condensed matter", "astrophysic"]),
    ("N1 Natural Science", "Natural Science", "Chemistry",
     ["chemistr", "chemical", "polymer", "chemist", "inorganic", "organic chemistry", "chemical element", "molecule", "compound", "periodic table"]),
    ("N1 Natural Science", "Natural Science", "Astronomy",
     ["astronom", "constellation", "star", "planet", "galax", "cosmolog", "celestial", "asteroid", "comet", "nebula"]),
    ("N1 Natural Science", "Natural Science", "Earth Science",
     ["geolog", "meteorolog", "climatolog", "oceanograph", "earthquake", "mineral", "earth science", "atmosphere", "seismolog", "volcano"]),
    ("N1 Natural Science", "Natural Science", "Biology",
     ["biolog", "animal", "plant", "ecolog", "genetic", "gene", "cell", "evolution", "microb", "bird", "insect", "mammal", "fungus", "fungi", "algae", "species", "taxonom", "botan", "zoolog", "ornitholog", "entomolog"]),
    # ---- N3 Life · Medicine · Agri/Forest (before N2: med/agri terms overlap biology) ----
    ("N3 Life Med AgriForest", "Medicine & Health", "Chinese Medicine",
     ["traditional chinese medicine", "acupuncture", "herbal medicine", "tcm", "moxibustion", "tuina"]),
    ("N3 Life Med AgriForest", "Medicine & Health", "Pharmacy",
     ["pharmac", "drug", "pharmaceutical", "pharmacolog", "medication", "pharmacy"]),
    ("N3 Life Med AgriForest", "Medicine & Health", "Public Health",
     ["public health", "epidemiolog", "pandemic", "epidemic", "sanitation", "hygiene", "vaccination", "vaccine"]),
    ("N3 Life Med AgriForest", "Medicine & Health", "Basic Medicine",
     ["medicine", "anatom", "physiolog", "patholog", "immunolog", "biomedical", "medical"]),
    ("N3 Life Med AgriForest", "Medicine & Health", "Clinical Medicine",
     ["clinical", "surgery", "surgeon", "internal medicine", "operation", "hospital", "diagnosis", "therap", "patient"]),
    ("N3 Life Med AgriForest", "Medicine & Health", "Special Medicine",
     ["forensic medicine", "military medicine", "aviation medicine", "dive medicine", "forensic"]),
    ("N3 Life Med AgriForest", "Agriculture/Forestry/Fishing", "Aquaculture/Fishery",
     ["aquaculture", "fishery", "fishing", "fish farm", "mariculture"]),
    ("N3 Life Med AgriForest", "Agriculture/Forestry/Fishing", "Animal Husbandry/Veterinary",
     ["animal husbandry", "veterinary", "livestock", "poultry", "cattle", "sheep", "grazing", "veterinarian"]),
    ("N3 Life Med AgriForest", "Agriculture/Forestry/Fishing", "Forestry",
     ["forestry", "forest", "tree", "afforestation", "timber", "silviculture"]),
    ("N3 Life Med AgriForest", "Agriculture/Forestry/Fishing", "Horticulture",
     ["horticulture", "flower", "fruit", "vegetable", "garden", "botanical garden"]),
    ("N3 Life Med AgriForest", "Agriculture/Forestry/Fishing", "Agronomy",
     ["agricultur", "agronom", "crop", "farm", "cultivation", "harvest", "irrigation", "agrarian"]),
    # ---- N2 Engineering & Technology ----
    ("N2 Engineering & Tech", "Engineering & Technology", "Computer/AI",
     ["comput", "computer science", "software", "algorithm", "artificial intelligence", "machine learning", "program", "programming", "internet", "database", "data structure", "information technolog", "cyber", "neural network"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Electronics/Telecom",
     ["electronic", "telecommunication", "telecom", "signal", "circuit", "semiconductor", "radio", "radar", "antenna"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Aerospace",
     ["aviation", "aerospace", "astronaut", "rocket", "satellite", "aircraft", "airplane", "spacecraft", "space flight"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Mechanical",
     ["mechanical", "robot", "engine", "machine tool", "mechanical engineering", "turbine", "gear"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Materials/Chemical Eng",
     ["material", "nanomaterial", "chemical engineering", "metallurg", "ceramic", "polymer", "materials science", "alloy"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Architecture/Civil",
     ["architecture", "civil engineering", "bridge", "structural engineering", "architect", "building", "construction"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Energy/Power",
     ["energy", "electric power", "nuclear power", "solar", "wind power", "battery", "fuel", "power generation", "renewable"]),
    ("N2 Engineering & Tech", "Engineering & Technology", "Transport",
     ["railway", "ship", "automobile", "highway", "subway", "transport", "traffic", "port", "locomotive", "tram"]),
    # ---- N4 Humanities & Thought ----
    ("N4 Humanities & Thought", "Humanities & Thought", "Religion",
     ["religion", "buddhism", "taoism", "christian", "islam", "theology", "temple", "church", "monk", "deity", "monastery", "mosque", "priest"]),
    ("N4 Humanities & Thought", "Humanities & Thought", "Philosophy",
     ["philosoph", "thought", "confucian", "ethics", "metaphysic", "epistemolog", "philosopher"]),
    ("N4 Humanities & Thought", "Humanities & Thought", "Linguistics",
     ["linguistic", "grammar", "vocabular", "dialect", "phonolog", "phonetics", "language", "semantics", "morpholog"]),
    ("N4 Humanities & Thought", "Humanities & Thought", "Literature",
     ["literature", "novel", "poet", "poetry", "prose", "writer", "author", "literary", "essayist", "novelist", "playwright", "fiction"]),
    ("N4 Humanities & Thought", "Humanities & Thought", "Logic/Aesthetics",
     ["logic", "aesthetics", "aesthetic", "reasoning"]),
    # ---- N5 Society · System · History/Geo ----
    ("N5 Society System History/Geo", "History & Archaeology", "Archaeology",
     ["archaeolog", "archaeological", "ruin", "tomb", "artifact", "excavation", "ancient site", "fossil"]),
    ("N5 Society System History/Geo", "History & Archaeology", "Historiography",
     ["historiograph", "historian", "philosophy of history", "historical method"]),
    ("N5 Society System History/Geo", "History & Archaeology", "History by Region",
     ["history of", "dynasty", "ancient", "medieval", "byzantine", "ottoman", "crusade", "historical event", "century", "imperial"]),
    ("N5 Society System History/Geo", "History & Archaeology", "World History",
     ["world history", "ancient rome", "ancient greece", "middle ages", "modern history", "renaissance", "cold war"]),
    ("N5 Society System History/Geo", "History & Archaeology", "Special History",
     ["economic history", "cultural history", "history of science", "military history", "art history", "religious history"]),
    ("N5 Society System History/Geo", "Geography & Places", "Topography",
     ["topograph", "landform", "plain", "basin", "plateau", "desert", "canyon", "mountain range", "valley"]),
    ("N5 Society System History/Geo", "Geography & Places", "Physical Geography",
     ["physical geography", "mountain", "river", "lake", "ocean", "glacier", "climate", "island arc", "sea"]),
    ("N5 Society System History/Geo", "Geography & Places", "Human Geography",
     ["human geography", "cultural geography", "settlement", "demograph", "population geography"]),
    ("N5 Society System History/Geo", "Geography & Places", "Administrative Division",
     ["administrative division", "province", "municipality", "prefecture", "county", "district", "region", "state", "canton"]),
    ("N5 Society System History/Geo", "Geography & Places", "Country/Region",
     ["countr", "sovereign state", "republic", "kingdom", "nation", "territory", "capital city"]),
    ("N5 Society System History/Geo", "Society & System", "Military",
     ["militar", "soldier", "general", "army", "weapon", "war", "battle", "navy", "infantry", "air force", "armed forces", "regiment", "brigade"]),
    ("N5 Society System History/Geo", "Society & System", "Law",
     ["law", "legal", "judge", "lawyer", "judicial", "constitution", "criminal law", "civil law", "court", "jurisprudence", "attorney"]),
    ("N5 Society System History/Geo", "Society & System", "Politics",
     ["politic", "politician", "official", "government", "party", "president", "prime minister", "parliament", "congress", "senator", "election", "mayor", "governor"]),
    ("N5 Society System History/Geo", "Society & System", "Economy/Finance",
     ["econom", "finance", "bank", "stock", "currenc", "trade", "corporation", "company", "fiscal", "investment", "market", "business"]),
    ("N5 Society System History/Geo", "Society & System", "Journalism/Media",
     ["journalism", "journalist", "news", "broadcast", "news agency", "newspaper", "press", "media", "reporter"]),
    ("N5 Society System History/Geo", "Society & System", "Sociology/Demography/Ethnicity",
     ["sociolog", "demograph", "population", "ethnic", "ethnicity", "people", "tribe", "minority", "social"]),
    ("N5 Society System History/Geo", "Society & System", "Education",
     ["education", "school", "teaching", "pedagog", "university", "college", "academic", "curriculum", "student"]),
    ("N5 Society System History/Geo", "Society & System", "Management",
     ["management", "business administration", "project management", "public administration", "organization"]),
    # ---- N6 Art · Life · Pop ----
    ("N6 Art Life Pop", "Art & Media", "Fine Art/Calligraphy/Sculpture",
     ["fine art", "painting", "painter", "calligraph", "sculpture", "sculptor", "oil painting", "mural", "portrait", "art museum"]),
    ("N6 Art Life Pop", "Art & Media", "Photography",
     ["photograph", "photographer", "photo", "camera"]),
    ("N6 Art Life Pop", "Art & Media", "Design/Craft",
     ["design", "craft", "graphic design", "industrial design", "decorative art", "fashion design"]),
    ("N6 Art Life Pop", "Art & Media", "Theatre/Opera",
     ["theatre", "theater", "drama", "play", "opera", "stage", "broadway", "musical theatre"]),
    ("N6 Art Life Pop", "Art & Media", "Dance",
     ["dance", "dancer", "ballet", "choreograph", "choreographer"]),
    ("N6 Art Life Pop", "Art & Media", "Music",
     ["music", "song", "singer", "band", "musician", "composer", "musical instrument", "conductor", "album", "record", "ballad", "orchestra", "symphony"]),
    ("N6 Art Life Pop", "Art & Media", "Film/TV",
     ["film", "movie", "television", "tv series", "director", "actor", "actress", "documentary", "film festival", "cinema", "screenplay", "anime"]),
    ("N6 Art Life Pop", "Art & Media", "Media/Entertainment",
     ["media", "entertainment", "host", "magazine", "variety show", "celebrity", "show business"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Animation/Pop Culture",
     ["animation", "anime", "manga", "comic", "pop culture", "idol", "light novel", "cartoon", "fictional character"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Game/Esports",
     ["game", "video game", "esports", "board game", "electronic game", "gaming", "playstation", "nintendo", "rpg"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Fashion/Beauty",
     ["fashion", "apparel", "beauty", "cosmetic", "costume", "model", "runway", "clothing"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Tourism",
     ["tourism", "tourist attraction", "sightseeing", "travel", "travel guide", "landmark"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Folklore/Festival",
     ["folklore", "festival", "tradition", "custom", "holiday", "carnival", "ceremony", "ritual"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Food/Cuisine",
     ["food", "cuisine", "cooking", "culinary", "dish", "recipe", "beverage", "tea", "wine", "restaurant", "gastronom"]),
    ("N6 Art Life Pop", "Life & Pop Culture", "Sports",
     ["sport", "athletic", "athlete", "football", "soccer", "basketball", "olympic", "league", "championship", "tournament", "player", "medal", "tennis", "athletics", "swimming", "gymnastic", "boxing", "racing", "baseball", "cricket", "volleyball", "golf", "hockey", "marathon", "wrestling", "judo", "taekwondo", "martial art"]),
]

# 预编译:每学科一个正则(英文关键词 OR,case-insensitive)
_COMPILED_EN = []
for a1, a2, a3, kws in SUBJECT_MAP_EN:
    pat = re.compile("|".join(re.escape(k) for k in kws), re.IGNORECASE)
    _COMPILED_EN.append((a1, a2, a3, pat))

A3_ORDER_EN = [t[2] for t in _COMPILED_EN]  # 63 学科顺序(优先级)


def classify_subject_en(categories):
    """英文 categories → (A1_en, A2_en, A3_en) 或 (None,None,None)。按优先级首个命中。"""
    if not categories:
        return None, None, None
    cats = " ".join(str(c) for c in categories)
    for a1, a2, a3, pat in _COMPILED_EN:
        if pat.search(cats):
            return a1, a2, a3
    return None, None, None


if __name__ == "__main__":
    # 抽样验命中率
    import json, collections, sys
    path = "data/wiki_data/doc_goodwiki_h_score.jsonl"
    n = matched = 0
    cnt = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); n += 1
            a1, a2, a3 = classify_subject_en(r.get("categories", []))
            if a3:
                matched += 1; cnt[a3] += 1
            if n >= 30000:
                break
    print(f"前{n}篇 命中学科 {matched}({matched/n*100:.0f}%) 覆盖 {len(cnt)}/63 学科")
    print("Top10 学科:", cnt.most_common(10))
    print("最少5学科:", cnt.most_common()[-5:])