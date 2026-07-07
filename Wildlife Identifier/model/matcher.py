import json
from collections import deque

# Load dataset
def load_animals():
    with open("data/animals.json", encoding="utf-8") as f:
        return json.load(f)

# Normalize
def normalize(word):
    synonyms = {
        "big": "large",
        "huge": "large",
        "pet": "domestic",
        "home": "domestic"
    }
    return synonyms.get(word, word)

# Build graph (animals connected by shared features)
def build_graph(animals):
    graph = {}

    for a in animals:
        graph[a["name"]] = []

    for i in range(len(animals)):
        for j in range(i + 1, len(animals)):

            common = set(animals[i]["features"]) & set(animals[j]["features"])

            # connect if they share enough features
            if len(common) >= 2:
                graph[animals[i]["name"]].append(animals[j]["name"])
                graph[animals[j]["name"]].append(animals[i]["name"])

    return graph

# Score function
def calculate_score(user_features, animal):
    score = 0

    for f in user_features:
        for af in animal["features"]:
            if f == af:
                score += 5
            elif f in af or af in f:
                score += 2

    return score

# MAIN FUNCTION (REAL BFS)
def match_animal(user_features):
    animals = load_animals()
    user_features = [normalize(f) for f in user_features]

    graph = build_graph(animals)

    # Step 1: Find best starting node
    best_animal = None
    best_score = 0

    for animal in animals:
        score = calculate_score(user_features, animal)

        if score > best_score:
            best_score = score
            best_animal = animal

    if not best_animal:
        return [], 0

    # Step 2: BFS traversal
    visited = set()
    queue = deque()

    queue.append(best_animal["name"])
    visited.add(best_animal["name"])

    results = []

    name_to_animal = {a["name"]: a for a in animals}

    while queue:
        current_name = queue.popleft()
        current_animal = name_to_animal[current_name]

        score = calculate_score(user_features, current_animal)

        if score > 0:
            results.append({
                "animal": current_animal,
                "score": score
            })

        # explore neighbors (REAL BFS step)
        for neighbor in graph[current_name]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    # sort results
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    best_score = results[0]["score"]

    # confidence filtering
    final = [
        r["animal"] for r in results if r["score"] >= best_score * 0.9
    ]

    return final, best_score