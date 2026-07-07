import spacy

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Extract meaningful words
def extract_features(text):
    doc = nlp(text.lower())

    keywords = []

    for token in doc:
        if token.pos_ in ["NOUN", "ADJ", "VERB"]:
            keywords.append(token.lemma_)

    return keywords