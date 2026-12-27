"""Vérifications automatiques (sans Internet ni clé API)."""
import rag


def test_offres_coherentes():
    offres = rag.charger_offres()
    assert set(offres["operateur"]) == set(rag.FICHIERS)
    assert (offres["prix_dh"] > 0).all()


def test_budget():
    assert (rag.filtrer(rag.charger_offres(), list(rag.FICHIERS), budget=100)["prix_dh"] <= 100).all()


def test_verificateur():
    assert rag.verifier_prix("Offre à 99 DH", "prix 99 DH")[1] == []
    assert rag.verifier_prix("Offre à 1 234 DH et 77,5 Dh", "99")[1] == [77.5, 1234.0]


def test_flotte():
    s = rag.simuler_flotte(rag.charger_offres(), 10, 20)
    assert set(s["operateur"]) == {"Orange", "Maroc Telecom"}
    assert (s["total_mensuel_dh"] == s["prix_dh"] * 10).all()
