# Telecom AI Advisor

## Lancer (Windows, terminal de VS Code ouvert dans ce dossier)
1. `.\1_installer.bat` : installe les bibliothèques et crée la base (une seule fois, Internet requis).
2. Ouvrir `.env` et coller la clé Gemini (créée sur https://aistudio.google.com) après `GOOGLE_API_KEY=`.
3. `.\2_lancer.bat` : ouvre l'application dans le navigateur.

Sans clé : choisir « Sans IA » dans l'application.

## Architecture
PDF -> PyMuPDF -> segments + métadonnées -> embeddings HuggingFace -> ChromaDB
Question -> recherche hybride (sens + mots-clés BM25), opérateur par opérateur
         -> offres filtrées + extraits -> Gemini / Ollama -> vérification des prix -> réponse + sources

## Apports par rapport à l'énoncé
- Preuve visuelle : page du catalogue affichée
- Contrôle des montants cités par le modèle
- Recherche hybride et tableau d'offres structuré
- Simulateur de coût pour une flotte d'entreprise

## Limites
- Le catalogue inwi fourni ne concerne que les particuliers.
- `offres.csv` couvre les offres principales (pas tous les pass, le roaming ou le fixe).
- Le contrôle des prix vérifie qu'un montant existe dans les sources, pas qu'il est attribué à la bonne offre.
- Une partie des pages inwi (listes de pays) est exclue de la recherche.
