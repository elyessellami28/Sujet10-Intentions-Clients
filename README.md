
# Sujet 10 · Intentions des messages clients

**Projet de Machine Learning · IIT Sfax · Année universitaire 2026–2027**

**Équipe : L'Esprit Oblique**

---

## 1. Présentation du projet

Le projet vise à aider le service client d'une boutique en ligne à orienter automatiquement les messages reçus en anglais vers l'équipe compétente.

À partir du texte d'un message client, le système prédit sa catégorie parmi les 11 catégories disponibles dans le jeu de données.

Il s'agit d'un problème de **classification supervisée multiclasse** en traitement automatique du langage naturel (NLP).

### Liens du projet

| Livrable | Lien |
|---|---|
| Notebook Google Colab | [Ouvrir le notebook en lecture](https://colab.research.google.com/drive/1EWNTyADF62egd0k7BkVUjGdF3_6Rq6ph?usp=sharing) |
| Application Streamlit | [Accéder à l'application](https://sujet10-intentions-clients-tzfncf8wcoodirzeqfewqt.streamlit.app/) |
| Dépôt GitHub | [Sujet10-Intentions-Clients](https://github.com/elyessellami28/Sujet10-Intentions-Clients) |
| Journal d'utilisation de l'IA | [JOURNAL_IA.md](JOURNAL_IA.md) |
| Présentation finale | [Presentation_Sujet10.pdf](Presentation_Sujet10.pdf) |

Le notebook Google Colab est partagé en lecture avec toute personne disposant du lien.

---

## 2. Cadrage du problème

| Élément | Description |
|---|---|
| Contexte | Service client d'une boutique en ligne |
| Besoin | Orienter chaque message client vers l'équipe compétente |
| Type de problème | Classification supervisée multiclasse |
| Variable d'entrée | `instruction` |
| Variable cible | `category` |
| Nombre de classes | 11 catégories |
| Langue des messages | Anglais |
| Métrique principale | F1-macro |
| Métrique complémentaire | Accuracy |

La variable cible `category` représente la famille de demandes à prédire. Elle correspond au choix retenu par l'équipe pour le projet.

La variable `intent` décrit plus précisément le type de demande associé à une catégorie. Elle est exclue des entrées du modèle, car son utilisation pourrait révéler directement la catégorie recherchée.

Les autres variables exclues sont :

- `response` : réponse associée au message, disponible après le routage ;
- `flags` : informations de génération linguistique qui ne correspondent pas au texte directement fourni par le client.

Une baseline naïve, qui prédit systématiquement la catégorie majoritaire, sert de référence pour comparer les modèles.

---

## 3. Données et préparation · J1

### 3.1 Source des données

Le projet utilise le jeu de données **Bitext Customer Support Training Dataset**.

- **Fichier :** `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`
- **Source :** Bitext sur Hugging Face.
- **Licence indiquée :** CDLA-Sharing-1.0.
- **Lien :** [Consulter le jeu de données](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

Le fichier initial contient **26 872 lignes et 5 colonnes** :

`flags`, `instruction`, `category`, `intent` et `response`.

### 3.2 Exploration et qualité des données

Les principales observations sont les suivantes :

| Indicateur | Résultat |
|---|---:|
| Nombre initial de messages | 26 872 |
| Nombre de colonnes | 5 |
| Nombre de catégories | 11 |
| Valeurs manquantes | 0 |
| Doublons exacts de `instruction` | 2 237 |
| Répétitions normalisées retirées | 3 052 |
| Messages conservés après nettoyage | 23 820 |
| Messages contenant des marqueurs `{{...}}` | 24,8 % |
| Messages contenant des nombres de 5 chiffres ou plus | 1 074 |

La catégorie la plus représentée est `ACCOUNT`, avec **5 986 messages (22,28 %)**.

La catégorie la moins représentée est `CANCEL`, avec **950 messages (3,54 %)**.

Les effectifs des catégories sont donc inégaux.

Les marqueurs synthétiques sont particulièrement présents dans :

- `ORDER` : 72,89 % ;
- `INVOICE` : 44,77 % ;
- `ACCOUNT` : 30,62 %.

Parmi les 1 074 messages contenant des nombres de cinq chiffres ou plus, 1 037 appartiennent à `INVOICE` et 37 à `ORDER`.

Les messages comportent entre 1 et 16 mots, avec une médiane globale de 9 mots.

### 3.3 Nettoyage et traitement du texte

Le nettoyage comprend les étapes suivantes :

1. Identification des répétitions à partir d'une clé normalisée.
2. Normalisation de la casse et des espaces.
3. Masquage des marqueurs de type `{{...}}` par le terme `champ`.
4. Remplacement des nombres de cinq chiffres ou plus par le terme `nombre`.
5. Conservation de la négation et de la ponctuation.

Les répétitions normalisées sont retirées en conservant une seule occurrence par clé. Aucun conflit d'étiquette n'a été détecté.

Après nettoyage, **23 820 messages** sont conservés.

### 3.4 Découpage des données

Les données sont séparées en deux ensembles avec un découpage stratifié de 80/20 et `random_state=42`.

| Ensemble | Nombre de messages |
|---|---:|
| Entraînement | 19 056 |
| Test | 4 764 |
| Total | 23 820 |

Le contrôle du recouvrement des messages normalisés entre les deux ensembles donne **0**.

La stratification permet de conserver des proportions proches pour les 11 catégories dans les deux ensembles.

Le `LabelEncoder` est ajusté uniquement sur les étiquettes d'entraînement, puis appliqué aux étiquettes de test.

La vectorisation TF-IDF intervient à l'étape de modélisation, conformément au protocole du projet.

### 3.5 Conclusion du J1

La préparation des données a permis d'obtenir un jeu de données nettoyé et organisé pour la modélisation.

Le contrôle des répétitions, le traitement des marqueurs synthétiques et le découpage stratifié permettent de limiter certains risques de fuite de données entre les ensembles d'entraînement et de test.

Une limite importante demeure : le corpus utilisé est synthétique et ses formulations peuvent être régulières.

---

## 4. Modélisation et évaluation · J2 et J3

### 4.1 Approches comparées

Trois approches ont été évaluées sur le même ensemble de test de **4 764 messages** :

1. **Baseline naïve :** prédit systématiquement la catégorie majoritaire `ACCOUNT`.
2. **Régression logistique + TF-IDF :** transforme les messages en représentations TF-IDF avant la classification.
3. **Naive Bayes + TF-IDF :** utilise également TF-IDF avec un classifieur Naive Bayes.

Les performances sont évaluées avec deux métriques :

- **Accuracy :** proportion de prédictions correctes.
- **F1-macro :** moyenne des scores F1 des différentes catégories, sans favoriser les catégories majoritaires.

### 4.2 Résultats globaux

| Modèle | Accuracy | F1-macro | Erreurs |
|---|---:|---:|---:|
| Baseline naïve | 0,2152 | 0,0322 | 3 739 |
| Régression logistique + TF-IDF | **0,9948** | **0,9944** | **25 / 4 764** |
| Naive Bayes + TF-IDF | 0,9933 | 0,9935 | 32 / 4 764 |

La régression logistique obtient les meilleurs résultats sur les deux métriques.

Elle commet 25 erreurs sur 4 764 messages, contre 32 pour Naive Bayes.

Les deux modèles TF-IDF dépassent largement la baseline naïve.

### 4.3 Analyse des erreurs par catégorie

Nombre d'erreurs observées sur le jeu de test :

| Catégorie | Régression logistique | Naive Bayes |
|---|---:|---:|
| ACCOUNT | 0 | 0 |
| CANCEL | 0 | 0 |
| CONTACT | 2 | 2 |
| DELIVERY | 8 | 16 |
| FEEDBACK | 0 | 0 |
| INVOICE | 1 | 1 |
| ORDER | 1 | 4 |
| PAYMENT | 6 | 2 |
| REFUND | 2 | 3 |
| SHIPPING | 1 | 1 |
| SUBSCRIPTION | 4 | 3 |
| **Total** | **25** | **32** |

Pour la régression logistique, les principales difficultés concernent `DELIVERY`, `PAYMENT` et `SUBSCRIPTION`.

Pour Naive Bayes, la catégorie `DELIVERY` concentre le plus grand nombre d'erreurs.

Ces confusions peuvent notamment être liées à la proximité du vocabulaire utilisé dans les demandes concernant les commandes, les paiements et les livraisons.

### 4.4 Interprétation des résultats

La régression logistique associée à TF-IDF est retenue comme modèle final du projet.

Elle présente les meilleurs résultats globaux sur le jeu de test utilisé.

Cependant, ces performances doivent être interprétées avec prudence. Le caractère synthétique du jeu de données et la régularité de certaines formulations peuvent rendre l'évaluation interne plus favorable que les performances obtenues sur de véritables messages clients.

---

## 5. Application web · Streamlit

Une application web a été développée avec **Streamlit** afin de permettre de tester le modèle de classification.

L'utilisateur peut saisir un message client en anglais et obtenir la catégorie prédite par le modèle.

**Accès à l'application :**

[Classification des messages clients — Streamlit](https://sujet10-intentions-clients-tzfncf8wcoodirzeqfewqt.streamlit.app/)

### Fichiers principaux de l'application

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit et logique de prédiction |
| `model.joblib` | Pipeline de classification sauvegardé |
| `requirements.txt` | Dépendances Python nécessaires |

Le modèle utilisé dans l'application correspond à la régression logistique avec préparation du texte.

---

## 6. Limites du projet et précautions d'utilisation

Plusieurs limites doivent être prises en compte :

- **Nature synthétique des données :** les messages du jeu Bitext sont construits et ne représentent pas nécessairement toute la diversité des demandes réelles.
- **Généralisation :** les scores élevés obtenus sur le jeu de test ne garantissent pas les mêmes performances en production.
- **Messages ambigus :** un message contenant plusieurs demandes peut relever de plusieurs catégories.
- **Langue :** le jeu utilisé contient des messages en anglais. Les performances ne sont pas établies pour le français, l'arabe ou d'autres langues.
- **Proximité du vocabulaire :** certaines confusions concernent notamment `DELIVERY`, `PAYMENT`, `SUBSCRIPTION` et `ORDER`.

L'application doit donc être considérée comme un **outil d'aide au routage**, et non comme un remplacement complet du jugement humain.

Une vérification humaine reste pertinente pour les messages ambigus ou importants.

---

## 7. Équipe et répartition du travail

**Équipe : L'Esprit Oblique**

| Membre | Rôle principal | Contribution |
|---|---|---|
| Chabbouh Rayen | Analyste données | Préparation, exploration et contrôle des données |
| Lajmi Ahmed | Modélisateur | Modélisation et comparaison des modèles |
| Chtourou Mariem | Évaluateur | Vérification des résultats et analyse des erreurs |
| Hammi Rayhan | Documentaliste | Documentation, README et journal IA |
| Sellami Elyes | Présentateur | Application Streamlit et préparation de la présentation |

Chaque membre doit pouvoir expliquer les choix méthodologiques, les étapes réalisées et les parties du code liées à sa contribution.

---

## 8. Sources et outils utilisés

### Sources principales

- **Jeu de données :** [Bitext Customer Support Training Dataset — Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- **Environnement de travail :** [Google Colab](https://colab.research.google.com/drive/1EWNTyADF62egd0k7BkVUjGdF3_6Rq6ph?usp=sharing).
- **Cours :** supports du cours de Machine Learning de l'IIT Sfax.
- **Documentation technique :** documentation des bibliothèques Python utilisées dans le projet.

### Utilisation de l'intelligence artificielle

Des assistants d'intelligence artificielle ont été utilisés comme outils d'aide pour certaines tâches du projet : compréhension, correction, analyse, documentation et vérification.

Les utilisations, les demandes formulées, les suggestions retenues ou rejetées ainsi que les erreurs détectées et corrigées sont détaillées dans le fichier :

[JOURNAL_IA.md — Journal d'utilisation de l'intelligence artificielle](JOURNAL_IA.md).

Les propositions générées par les assistants ont été vérifiées et adaptées au projet. Les décisions finales restent sous la responsabilité de l'équipe.

---

## 9. Structure du dépôt GitHub

Les fichiers principaux du projet sont organisés à la racine du dépôt :

```text
Sujet10-Intentions-Clients/
│
├── app.py
├── model.joblib
├── requirements.txt
├── README.md
├── JOURNAL_IA.md
└── Presentation_Sujet10.pdf
```

Le notebook Google Colab est accessible à partir du lien partagé dans la section des livrables.

---

## 10. Vérifications avant le dépôt final

- [ ] Vérifier que le notebook Colab est accessible en lecture à toute personne disposant du lien.
- [ ] Vérifier que l'application Streamlit est accessible.
- [ ] Vérifier que le dépôt GitHub est public.
- [ ] Vérifier que `JOURNAL_IA.md` est présent à la racine du dépôt.
- [ ] Vérifier que `Presentation_Sujet10.pdf` est présent à la racine du dépôt.
- [ ] Vérifier que les liens du README fonctionnent.
- [ ] Vérifier que les fichiers déposés correspondent aux versions finales du projet.

---

**Projet réalisé par l'équipe L'Esprit Oblique — IIT Sfax — 2026–2027.**
