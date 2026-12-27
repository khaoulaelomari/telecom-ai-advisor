"""À lancer une fois (et après tout changement des PDF ou de offres.csv)."""
import rag

print("Préparation des documents et création de la base vectorielle...")
nombre = rag.construire_index(rag.modele_embeddings())
print(f"Terminé : {nombre} segments enregistrés dans ChromaDB.")
