# Job Fit Evaluator — Guide technique pour entretien

---

## Vue d'ensemble

Le Job Fit Evaluator est un **agent LangGraph** qui évalue l'adéquation entre une offre d'emploi et un CV.

Quand tu colles une offre, l'agent fait trois choses dans l'ordre :
1. Extrait les compétences requises de l'offre
2. Cherche dans ton CV les sections les plus pertinentes (RAG)
3. Donne un score 0-10 avec les forces, les lacunes et un verdict (apply / apply with caveats / skip)

**Pourquoi ce projet ?** Pour démontrer une stack Python agentic de bout en bout : LangGraph + RAG + Chroma + Streamlit + eval harness. Tout ce que les postes AI Engineer demandent en Python, que tu n'avais pas encore de projet à montrer.

---

## LangGraph : pourquoi un graphe ?

### Le problème qu'il résout

Un LLM seul ne peut pas appeler des outils et décider quoi faire en fonction du résultat. LangGraph permet de décrire un **graphe d'états** où le LLM est un noeud, les outils sont des noeuds, et des conditions décident de la transition.

### Le graphe du projet

```
START → llm → (a-t-il fait des tool_calls ?) → oui : tools → llm → ...
                                               → non : END
```

Le LLM reçoit le message, décide d'appeler un outil, LangGraph exécute l'outil, renvoie le résultat au LLM, le LLM décide d'appeler un autre outil ou de répondre. La boucle s'arrête quand le LLM ne fait plus de tool_calls.

### Les pièces clés dans `src/agent.py`

**`AgentState`** : le type de l'état partagé entre tous les noeuds du graphe.
```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```
`add_messages` est un **reducer** : au lieu de remplacer la liste à chaque noeud, il *ajoute* les nouveaux messages. C'est ce qui permet d'accumuler l'historique de la conversation entre l'agent et les outils.

**`call_llm`** : le noeud LLM. Il prend l'état, appelle Claude Haiku avec les outils bindés, retourne le message de réponse.
```python
LLM = ChatAnthropic(model="claude-haiku-4-5-20251001").bind_tools(TOOLS)
```
`bind_tools` dit à Claude quels outils il peut appeler et comment ils sont structurés (descriptions + schemas de paramètres).

**`should_continue`** : la fonction de routage conditionnel.
```python
def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END
```
Si le dernier message de l'agent contient des `tool_calls`, on va vers le noeud `tools`. Sinon, on termine.

**`ToolNode`** : noeud fourni par LangGraph qui exécute automatiquement les outils demandés par le LLM et retourne les résultats sous forme de `ToolMessage`.

**La construction du graphe :**
```python
graph_builder = StateGraph(AgentState)
graph_builder.add_node("llm", call_llm)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "llm")
graph_builder.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "llm")
graph = graph_builder.compile()
```

### Pourquoi LangGraph plutôt que LangChain seul ?

LangChain a un `AgentExecutor` mais LangGraph donne un contrôle plus fin sur le graphe (loops, branches, state management). C'est ce que les postes senior demandent maintenant. LangGraph *est* la direction prise par LangChain pour les agents complexes.

---

## RAG : pourquoi pas juste coller le CV dans le prompt ?

### Le problème du contexte

Un CV fait ~1 500 tokens. Pour une seule évaluation ce n'est pas un problème. Mais :
- Le prompt système + l'offre + 3 tours d'outil + le CV = ~4 000-5 000 tokens par appel
- Si le CV faisait 10 000 tokens (un CV très détaillé), le coût par évaluation exploserait
- Le RAG montre aussi que tu sais construire un pipeline d'indexation, pas juste passer du texte

### Comment ça marche dans `src/rag.py`

**Étape 1 : découpage** (`RecursiveCharacterTextSplitter`)
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
```
Le CV est découpé en chunks de ~500 caractères avec 50 caractères de chevauchement. Le chevauchement évite de couper une phrase importante entre deux chunks.

**Étape 2 : embeddings** (`HuggingFaceEmbeddings`, modèle `all-MiniLM-L6-v2`)
Chaque chunk est transformé en un vecteur de 384 dimensions. Des phrases sémantiquement proches ont des vecteurs proches. C'est un modèle local, donc **zéro coût** et pas de dépendance réseau pour les embeddings.

Choix initial : `AnthropicEmbeddings` (voyage-3). Retiré parce que la classe n'existe plus dans `langchain_anthropic`. Remplacé par HuggingFace qui marche localement.

**Étape 3 : stockage** (Chroma)
```python
store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=str(CHROMA_DIR))
```
Chroma est une base vectorielle légère qui tourne en local. Elle persiste sur disque. Sur Streamlit Cloud, elle se reconstruit à chaque démarrage (c'est pour ça que `.chroma/` est dans `.gitignore`).

**Étape 4 : retrieval**
```python
return store.as_retriever(search_kwargs={"k": 5})
```
Quand l'outil `retrieve_cv_context` est appelé avec une query, Chroma calcule la similarité cosinus entre le vecteur de la query et tous les chunks, et retourne les 5 plus proches.

### `build_retriever_from_text` (pour l'upload PDF)

Même logique mais sans `persist_directory` : le store est **en mémoire**, spécifique à la session. Pas besoin de persister puisque c'est le CV d'un utilisateur anonyme.

---

## Les 3 outils : `src/tools.py`

### Le décorateur `@tool`

```python
@tool
def retrieve_cv_context(query: str) -> str:
    """Search the candidate's CV for sections relevant to a given query."""
    ...
```

`@tool` fait deux choses :
1. Il transforme la fonction en un objet `StructuredTool` que LangGraph peut invoquer
2. Il utilise la **docstring** comme description de l'outil pour le LLM — c'est ce que Claude lit pour savoir quand et comment appeler l'outil

La docstring est critique. Si elle est vague, le LLM ne sait pas quand appeler l'outil.

### `analyze_job_requirements`

Prend la JD, appelle Claude Haiku séparément (pas le même appel que l'agent principal), retourne un format structuré :
```
REQUIRED SKILLS: ...
NICE TO HAVE: ...
EXPERIENCE LEVEL: Junior / Mid / Senior
ROLE TYPE: ...
REMOTE: Yes / No / Partial
```
C'est un appel direct à l'API, pas via LangGraph. L'outil *peut* appeler un LLM lui-même — les outils ne sont pas limités à de la logique déterministe.

### `retrieve_cv_context`

Appelle le retriever Chroma avec la query. Retourne les 5 chunks les plus pertinents concaténés. L'agent l'appelle 2-3 fois avec des queries différentes pour couvrir plusieurs aspects de l'offre.

**Le retriever global :**
```python
_retriever = None

def set_retriever(retriever):
    global _retriever
    _retriever = retriever
```
La variable globale permet à `app.py` d'injecter le retriever de la session (CV uploadé) sans refactoriser toute la chaîne. C'est simple et ça fonctionne dans le contexte Streamlit.

### `score_fit`

Prend les deux résultats précédents (requirements + CV context), appelle Haiku, retourne :
```
SCORE: 7/10
STRENGTHS: ...
GAPS: ...
VERDICT: apply with caveats
```

### Pourquoi 3 appels Haiku séparés ?

Chaque outil a une responsabilité unique. L'agent principal (aussi Haiku) orchestre. Total par évaluation : ~4 appels Haiku = ~$0.004. Si on avait tout mis dans un seul prompt, le LLM aurait du mal à tout faire en une fois et les résultats seraient moins structurés.

---

## Upload PDF : `app.py` + `src/tools.py`

### Extraction du texte

```python
from pypdf import PdfReader

def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    return "\n".join(page.extract_text() or "" for page in reader.pages)
```

`pypdf` lit le PDF page par page. `io.BytesIO` permet de lire le fichier en mémoire sans l'écrire sur disque. Le `or ""` gère les pages sans texte extractible (images, tableaux scannés).

### Session state Streamlit

```python
if uploaded.name != st.session_state.get("cv_filename"):
    text = extract_pdf_text(uploaded)
    retriever = build_retriever_from_text(text)
    set_retriever(retriever)
    st.session_state["cv_filename"] = uploaded.name
```

`st.session_state` persiste entre les reruns Streamlit (chaque interaction relance le script). Sans ça, le CV serait réindexé à chaque clic sur le bouton — ce serait lent et coûteux. On ne réindexe que si le fichier change.

### Pourquoi pas `@st.cache_resource` pour l'upload ?

`@st.cache_resource` est un cache **global** partagé entre toutes les sessions. Parfait pour le retriever par défaut (toujours le même CV). Mauvais pour les uploads : deux utilisateurs avec des CVs différents auraient le même retriever. D'où le `session_state` + `set_retriever`.

---

## Eval harness : `src/eval.py`

### Pourquoi un eval harness ?

C'est ce qui distingue un projet sérieux d'un prototype. Sans eval :
- Tu ne sais pas si l'agent régresse quand tu modifies le prompt
- Tu ne peux pas mesurer objectivement la qualité des sorties

Le même principe que le benchmark Wooly dans Magical Chart (50 cas, 100% de conformité vérifiée), mais en Python.

### Structure d'un cas de test

```python
Case(
    id="TC-01-agentic-fit",
    job_snippet="...",
    expected_verdict="apply",
    must_mention=["MCP", "Anthropic"],
)
```

- `expected_verdict` : le mot doit apparaître dans la sortie (apply / apply with caveats / skip)
- `must_mention` : liste de termes qui *doivent* apparaître — vérifie que l'agent identifie les bons points forts
- `must_not_mention` : garde contre les hallucinations ou les fuites de données

### Les 5 cas couvrent

| ID | Cas | Verdict attendu |
|----|-----|----------------|
| TC-01 | FDE agentic, LangGraph, MCP | apply |
| TC-02 | Senior Blockchain Engineer | skip |
| TC-03 | Junior Data Analyst, Power BI | apply with caveats |
| TC-04 | ML Engineer, PyTorch, SageMaker | apply with caveats |
| TC-05 | AI Implementation Consultant | apply |

TC-02 teste que l'agent dit bien "skip" sur un poste complètement hors profil (blockchain), pas juste qu'il donne un score bas.

### Lancer l'eval

```bash
python -m src.eval
```

Sortie attendue :
```
Running 5 eval cases...

  [TC-01-agentic-fit] ... PASS
  [TC-02-blockchain-mismatch] ... PASS
  [TC-03-junior-data] ... PASS
  [TC-04-ml-engineer] ... PASS
  [TC-05-consulting-fit] ... PASS

==================================================
Result: 5/5 passed
==================================================
```

---

## Questions d'entretien probables et réponses directes

### "C'est quoi LangGraph ?"

> LangGraph est un framework de la suite LangChain qui permet de décrire des agents comme des graphes d'états. Chaque noeud est une fonction (un LLM, un outil, une logique custom), les arêtes définissent les transitions. L'intérêt par rapport à un AgentExecutor classique c'est le contrôle fin sur les boucles, les branches et le state partagé entre les noeuds.

### "C'est quoi le RAG ?"

> Retrieval-Augmented Generation : au lieu de mettre tout le document dans le prompt (coûteux, parfois impossible), on l'indexe dans une base vectorielle. Quand l'agent a besoin d'info, il cherche les passages les plus pertinents sémantiquement et ne met que ceux-là dans le contexte. Dans ce projet : le CV est découpé en chunks, chaque chunk est transformé en vecteur (all-MiniLM-L6-v2), stocké dans Chroma. La query de l'agent est elle aussi vectorisée, et on retourne les 5 chunks les plus proches par similarité cosinus.

### "Pourquoi Haiku et pas Sonnet ?"

> Pour un agent qui fait 3-4 appels par évaluation, Haiku est suffisant — les tâches sont bien définies (extraire des requirements, scorer un fit) et le format de sortie est contraint. Sonnet coûterait ~10x plus cher pour un gain marginal. J'ai fait le même arbitrage sur Magical Chart où Sonnet représentait 81% du coût sur un volume plus faible que Haiku.

### "Pourquoi Chroma et pas pgvector ?"

> Chroma est zero-infrastructure pour un projet de démonstration : pas de base de données à provisionner, ça marche localement et sur Streamlit Cloud. pgvector serait le bon choix si j'avais besoin de persister des CVs d'utilisateurs en base relationnelle (avec auth, historique, etc.), mais pour un demo ça aurait ajouté une dépendance inutile.

### "Comment tu gères plusieurs utilisateurs avec des CVs différents ?"

> Chaque session Streamlit a son propre retriever stocké dans `st.session_state`. Quand un utilisateur uploade un PDF, j'extrais le texte, je construis un Chroma in-memory (sans persist_directory), et j'injecte ce retriever dans le module tools via `set_retriever()`. Le retriever par défaut (mon CV) est lui mis en cache global via `@st.cache_resource` puisqu'il est identique pour tout le monde.

### "Comment tu évalues la qualité de l'agent ?"

> J'ai un eval harness de 5 cas avec des verdicts attendus (apply / apply with caveats / skip) et des assertions sur le contenu (must_mention). Chaque cas est passé en entier dans l'agent, et on vérifie que la sortie contient les bons mots-clés. C'est le même principe que le benchmark que j'ai construit pour Magical Chart (50 cas bilingues, 100% de conformité sur les outputs confidentiels). `python -m src.eval` pour lancer.

### "Qu'est-ce que tu changerais si c'était un vrai produit ?"

> Plusieurs choses :
> - Auth utilisateur et persistance des CVs en base (Supabase + pgvector)
> - Récupération automatique d'offres via l'API Remotive ou Adzuna
> - Cache du retriever par hash du CV (pas par nom de fichier)
> - Streaming des réponses dans l'UI au lieu d'attendre la fin
> - Monitoring des coûts par session (j'ai fait ça sur Magical Chart)

### "Tu aurais pu juste mettre le CV dans le prompt, non ?"

> Oui, pour ce projet c'est vrai — le CV fait ~1 500 tokens. Mais l'intérêt du RAG c'est d'abord de montrer que je sais construire ce pipeline (indexation, embeddings, retrieval, injection dans le contexte), et ensuite d'être prêt à scaler : si le CV fait 10 000 tokens ou si je veux indexer plusieurs documents (LinkedIn + portfolio + lettre de motivation), le RAG devient nécessaire.

---

## Stack complète en une phrase

> Agent LangGraph (Claude Haiku, 3 tools) + RAG (Chroma, HuggingFace all-MiniLM-L6-v2) + upload PDF (pypdf, session state) + eval harness (5 cas, verdicts attendus) + UI Streamlit déployée sur Streamlit Cloud.

Repo : github.com/florynepierson/job-match-agent  
App : job-matching-agent.streamlit.app
