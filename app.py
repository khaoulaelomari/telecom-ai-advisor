import pymupdf
import streamlit as st

import rag

st.set_page_config(page_title="Telecom AI Advisor", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Chargement de la base vectorielle...")
def charger_base():
    base = rag.ouvrir_base(rag.modele_embeddings())
    if not base.get(limit=1)["ids"]:
        raise RuntimeError("Base vide : lancez d'abord  python indexer.py")
    return base


@st.cache_data
def image_page(fichier, page):
    with pymupdf.open(rag.ROOT / "data" / fichier) as pdf:
        return pdf[page - 1].get_pixmap(dpi=110).tobytes("png")


offres = rag.charger_offres()

with st.sidebar:
    st.header("Mes critères")
    operateurs = st.multiselect("Opérateurs", list(rag.FICHIERS), default=list(rag.FICHIERS))
    client = st.selectbox("Profil", ["Tous", "particulier", "entreprise"])
    categorie = st.selectbox("Service", ["Tous", "mobile", "internet"])
    budget = st.number_input("Budget max par mois (DH, 0 = sans limite)", 0, 5000, 0, 50)
    data_min = st.number_input("Data minimale (Go, 0 = indifférent)", 0, 500, 0, 5)
    fournisseur = st.radio("Modèle de langage", ["Gemini", "Ollama", "Sans IA"])

st.title("📡 Telecom AI Advisor")
st.caption("inwi · Maroc Telecom · Orange : réponses fondées sur les catalogues fournis")
if not operateurs:
    st.warning("Choisissez au moins un opérateur.")
    st.stop()

onglets = st.tabs(["💬 Assistant", "📊 Comparateur", "🏢 Simulateur de flotte"])

with onglets[0]:
    with st.form("question"):
        question = st.text_area("Décrivez votre besoin",
                                placeholder="Quelles sont les offres mobiles proposées par les trois opérateurs ?")
        envoyer = st.form_submit_button("Recommander")
    if envoyer and question.strip():
        profil = client
        if profil == "Tous" and any(m in question.lower() for m in ("entreprise", "professionnel")):
            profil = "entreprise"
        selection = rag.filtrer(offres, operateurs, profil, categorie, budget, data_min)
        try:
            extraits = rag.rechercher(charger_base(), question, operateurs)
            if profil != "Tous":
                extraits = [d for d in extraits if d.metadata["client"] == profil]
            contexte = rag.construire_contexte(question, selection, extraits)
            with st.spinner("Rédaction de la recommandation..."):
                reponse = None if fournisseur == "Sans IA" else rag.generer(contexte, fournisseur)
            st.session_state["resultat"] = dict(
                question=question, reponse=reponse, contexte=contexte, selection=selection, extraits=extraits,
                absents=[o for o in operateurs if o not in set(selection["operateur"])], profil=profil)
        except Exception as erreur:
            st.session_state.pop("resultat", None)
            st.error(f"Erreur : {erreur}")

    r = st.session_state.get("resultat")
    if r:
        st.subheader(r["question"])
        for op in r["absents"]:
            st.info(f"Aucune offre {op} ne correspond (profil : {r['profil']}) dans le catalogue fourni.")
        if r["reponse"]:
            st.markdown(r["reponse"])
            cites, inconnus = rag.verifier_prix(r["reponse"], r["contexte"])
            if inconnus:
                st.error(f"⚠️ Montants introuvables dans les sources : {inconnus}. Ne pas s'y fier.")
            elif cites:
                st.success(f"✅ Les {len(cites)} montants cités figurent dans les sources fournies au modèle.")
        st.markdown("#### Offres correspondantes")
        st.dataframe(r["selection"].drop(columns=["fichier"]), hide_index=True)
        st.markdown("#### Sources : voir la preuve dans le catalogue")
        pages = sorted({(d.metadata["fichier"], d.metadata["page"]) for d in r["extraits"]}
                       | {(f, int(p)) for f, p in zip(r["selection"]["fichier"], r["selection"]["page"])})
        if pages:
            fichier, page = st.selectbox("Page à afficher", pages, format_func=lambda s: f"{s[0]} - page {s[1]}")
            st.image(image_page(fichier, page))
        with st.expander("Extraits transmis au modèle"):
            for d in r["extraits"]:
                st.markdown(f"**{d.metadata['fichier']}, page {d.metadata['page']}** ({d.metadata['type_service']})")
                st.text(d.page_content)

with onglets[1]:
    selection = rag.filtrer(offres, operateurs, client, categorie, budget, data_min)
    st.write(f"{len(selection)} offres correspondent à vos critères.")
    if len(selection):
        colonnes = st.columns(len(operateurs))
        for colonne, op in zip(colonnes, operateurs):
            du_operateur = selection[selection["operateur"] == op]
            if len(du_operateur):
                colonne.metric(op, f"dès {int(du_operateur['prix_dh'].min())} DH", f"{len(du_operateur)} offres",
                               delta_color="off")
            else:
                colonne.metric(op, "aucune offre")
        st.dataframe(selection.drop(columns=["fichier"]), hide_index=True)
        st.download_button("Télécharger (CSV)", selection.to_csv(index=False).encode("utf-8-sig"), "comparaison.csv")

with onglets[2]:
    lignes = st.slider("Nombre de lignes mobiles", 1, 200, 10)
    besoin = st.slider("Data par ligne (Go)", 1, 100, 20)
    simulation = rag.simuler_flotte(offres, lignes, besoin)
    simulation = simulation[simulation["operateur"].isin(operateurs)]
    if len(simulation):
        st.dataframe(simulation[["operateur", "offre", "prix_dh", "data_go", "voix",
                                 "total_mensuel_dh", "total_annuel_dh"]], hide_index=True)
        st.bar_chart(simulation, x="operateur", y="total_mensuel_dh")
    if "inwi" in operateurs:
        st.info("Le catalogue inwi fourni ne contient que des offres particuliers : "
                "inwi n'apparaît donc pas dans le simulateur entreprise.")
    st.caption("data_go = -1 signifie illimité. Prix TTC ; Maroc Telecom : engagement 12 mois. "
               "Les minutes incluses diffèrent d'une offre à l'autre ; frais d'accès non comptés.")
