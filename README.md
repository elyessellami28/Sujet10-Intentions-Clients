# Sujet 10 · Intentions des messages clients

**Machine Learning · IIT Sfax · Année universitaire 2026–2027**  
**Équipe : L'Esprit Oblique**

## Liens du projet

| Livrable | Lien |
|---|---|
| Notebook Google Colab · Données, modèles et évaluation | [Ouvrir le notebook Colab en lecture](https://colab.research.google.com/drive/1EWNTyADF62egd0k7BkVUjGdF3_6Rq6ph?usp=sharing) |
| Application Streamlit | [Ouvrir l'application de classification](https://sujet10-intentions-clients-tzfncf8wcoodirzeqfewqt.streamlit.app/) |
| Dépôt GitHub | [Sujet10-Intentions-Clients](https://github.com/elyessellami28/Sujet10-Intentions-Clients) |
| Journal d'utilisation de l'IA | [JOURNAL_IA.md](JOURNAL_IA.md) |
| Présentation finale | [Presentation_Sujet10.pdf](Presentation_Sujet10.pdf) |

Les notebooks Google Colab sont partagés en lecture avec toute personne disposant du lien. La présentation PDF est à ajouter à la racine du dépôt sous le nom `Presentation_Sujet10.pdf`.

## Structure du dépôt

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

`Presentation_Sujet10.pdf` doit être ajouté au dépôt avant le rendu final.

## 1. Problème · cadrage

Le projet vise à aider le service client d'une boutique en ligne à orienter chaque message reçu en anglais vers l'équipe compétente.

| Rubrique | Réponse |
|---|---|
| Utilisateur et décision | Le service client reçoit un message et doit déterminer l'équipe à laquelle le transmettre. |
| Type de tâche | Classification supervisée multiclasse à partir du texte du message. |
| Variable cible | `category`, famille de demandes à prédire. Le fichier chargé contient 11 catégories. Cette cible est conforme à celle validée oralement en S2, selon la confirmation de l'équipe du 25/11/2026. |
| Entrée du modèle | `instruction`, seul texte disponible à la réception du message. |
| Variables exclues | `intent` est une annotation plus précise associée à la catégorie et pourrait révéler la cible ; `response` correspond à la réponse associée au message, connue après le routage ; `flags` décrit des variations linguistiques utilisées pour générer le corpus. |
| Métrique principale | F1 macro, qui accorde le même poids à chacune des catégories. Elle est accompagnée de l'accuracy pour faciliter la lecture globale des résultats. |
| Référence de comparaison | Baseline naïve qui prédit systématiquement la catégorie la plus fréquente dans l'ensemble d'entraînement. |
| Risques identifiés | Les formulations synthétiques et les gabarits peuvent rendre l'évaluation interne trop optimiste. Les messages ambigus, contenant plusieurs demandes ou rédigés dans une autre langue peuvent nécessiter une revue humaine. |

## 2. Données · J1

### 2.1 Source et structure

- **Source :** fichier `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`, publié par Bitext sur Hugging Face.
- **Licence indiquée :** CDLA-Sharing-1.0.
- **Lien :** [Jeu de données Bitext sur Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- **Taille initiale :** 26 872 lignes et 5 colonnes : `flags`, `instruction`, `category`, `intent` et `response`.
- **Langue :** les messages sont en anglais.
- **Cible de travail :** `category`, qui comporte 11 classes dans le fichier chargé. Le jeu contient également 27 valeurs distinctes de `intent`.
- **Valeurs manquantes :** aucune valeur manquante n'a été détectée dans les cinq colonnes. Aucune ligne sans texte ou cible exploitable n'a été retirée.

### 2.2 Exploration et qualité des données

- **Répartition initiale de la cible :** `ACCOUNT` est la classe la plus représentée avec 5 986 messages (22,28 %), tandis que `CANCEL` est la moins représentée avec 950 messages (3,54 %). Les effectifs des classes sont donc inégaux.
- **Doublons exacts :** 2 237 messages ont une valeur `instruction` strictement identique, en comptant les occurrences au-delà de la première. Aucune ligne complète n'est dupliquée sur les cinq colonnes.
- **Répétitions après normalisation :** 3 052 messages répétés ont été retirés. Pour ce contrôle, une clé temporaire ignore la casse et les différences d'espacement, et masque les marqueurs `{{...}}` ainsi que les nombres de cinq chiffres ou plus. Aucune clé normalisée n'a présenté plusieurs catégories. Une seule ligne a donc été conservée par clé.
- **Marqueurs synthétiques :** 24,8 % des messages contiennent un marqueur de type `{{...}}`. Leur présence est particulièrement élevée dans `ORDER` (72,89 %), `INVOICE` (44,77 %) et `ACCOUNT` (30,62 %).
- **Nombres longs :** 1 074 messages contiennent un nombre de cinq chiffres ou plus ; 1 037 sont étiquetés `INVOICE` et 37 `ORDER`. Ces nombres peuvent correspondre à des identifiants ou à des artefacts du corpus synthétique.
- **Longueur des messages :** les messages comportent de 1 à 16 mots, avec une médiane globale de 9 mots. Les médianes par catégorie varient de 8 à 10 mots. La longueur seule ne suffit donc pas à distinguer les catégories.

### 2.3 Choix des variables

| Colonne | Décision et traitement | Justification |
|---|---|---|
| `instruction` | Conservée comme seule entrée. Les répétitions normalisées sont retirées avant le découpage. Le pipeline remplace les marqueurs `{{...}}` par `champ`, les nombres de cinq chiffres ou plus par `nombre`, met le texte en minuscules et normalise les espaces. | C'est le message disponible au moment où le service client doit effectuer le routage. |
| `category` | Conservée comme cible, séparée des entrées. Un `LabelEncoder` est ajusté sur `y_train`, puis appliqué à `y_test`. | Représente la famille de demandes à prédire. |
| `intent` | Exclue des entrées ; conservée dans les données pour l'analyse des erreurs au J3. | Annotation plus précise du type de demande. Dans ce jeu, chaque intention est associée à une seule catégorie ; l'utiliser comme entrée pourrait révéler directement la cible (fuite de cible). |
| `response` | Exclue des entrées. | Réponse associée au message, connue après le routage et donc indisponible au moment de la prédiction (fuite de données). |
| `flags` | Exclue des entrées. | Codes décrivant des variations linguistiques utilisées pour générer les formulations ; ils ne sont pas fournis par le client dans son message. |

### 2.4 Nettoyage et découpage

Après le retrait des répétitions normalisées, **23 820 messages** sont retenus. Aucune ligne n'a été retirée pour absence de texte ou de cible exploitable, et aucun conflit d'étiquette n'a été détecté.

Les données sont séparées en un ensemble d'entraînement et un ensemble de test avec un découpage stratifié 80/20 et `random_state=42` :

- **Entraînement :** 19 056 messages.
- **Test :** 4 764 messages.
- **Recouvrement de messages normalisés entre les deux ensembles :** 0.

La stratification conserve des proportions très proches pour les 11 catégories entre l'entraînement et le test. Le plus grand écart observé est de 0,016 point de pourcentage pour `SUBSCRIPTION`.

Le pipeline de préparation du texte applique `fit_transform` uniquement à l'ensemble d'entraînement, puis `transform` à l'ensemble de test. Les règles de nettoyage sont fixes et ne calculent pas de statistiques à partir des données. La négation et la ponctuation sont conservées. La vectorisation TF-IDF est utilisée à l'étape de modélisation (J2), conformément au cours ; elle n'est pas réalisée au J1.

Le `LabelEncoder` apprend les classes à partir de `y_train` uniquement, puis transforme `y_test` sans réapprentissage. Les codes numériques sont des identifiants de classes et ne représentent pas un ordre entre les catégories.

### 2.5 Conclusion du J1

Le jeu initial contient 26 872 messages. Après le contrôle des répétitions au niveau du texte, 23 820 messages sont conservés. Le contrôle retire 3 052 répétitions cohérentes, alors qu'aucune ligne complète n'est dupliquée sur les cinq colonnes et qu'aucun conflit d'étiquette n'est détecté.

Les catégories sont inégalement représentées. Les marqueurs `{{...}}` et les nombres de cinq chiffres ou plus sont associés à certaines catégories ; ils sont remplacés par des termes neutres dans le pipeline de préparation. Le découpage stratifié produit 19 056 messages d'entraînement et 4 764 messages de test, sans recouvrement de messages normalisés.

Le corpus est synthétique et ses formulations peuvent être régulières. Les résultats obtenus ultérieurement sur ce corpus pourraient donc être optimistes par rapport à des messages réels.

## 3. Modélisation et évaluation · J2 et J3

### 3.1 Protocole de comparaison

Trois approches ont été comparées sur le même jeu de test de **4 764 messages** :

1. **Baseline naïve :** prédit toujours la catégorie majoritaire observée dans l'entraînement, `ACCOUNT`.
2. **Régression logistique + TF-IDF :** transforme les messages en représentations TF-IDF, puis apprend un classifieur de régression logistique.
3. **Naive Bayes + TF-IDF :** utilise la même représentation TF-IDF avec un classifieur Naive Bayes.

Les performances sont évaluées avec l'accuracy et le F1-macro. Le F1-macro est particulièrement important ici, car il calcule la moyenne des F1 par catégorie sans donner plus de poids aux catégories majoritaires.

### 3.2 Résultats globaux

| Modèle | Accuracy | F1-macro | Nombre d'erreurs |
|---|---:|---:|---:|
| Baseline naïve | 0,2152 | 0,0322 | — |
| Régression logistique + TF-IDF | **0,9948** | **0,9944** | **25 / 4 764** |
| Naive Bayes + TF-IDF | 0,9933 | 0,9935 | 32 / 4 764 |

La régression logistique obtient les meilleurs résultats sur les deux métriques. Elle commet 25 erreurs, contre 32 pour Naive Bayes. Les deux modèles TF-IDF dépassent largement la baseline naïve, qui prédit toujours `ACCOUNT`.

### 3.3 Analyse des erreurs par catégorie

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

Pour la régression logistique, les principales difficultés concernent `DELIVERY` (8 erreurs), `PAYMENT` (6 erreurs) et `SUBSCRIPTION` (4 erreurs). Pour Naive Bayes, la catégorie `DELIVERY` concentre 16 erreurs, suivie de `ORDER` (4 erreurs).

Les deux modèles classent correctement tous les messages des catégories `ACCOUNT`, `CANCEL` et `FEEDBACK` dans ce jeu de test. Certaines confusions peuvent s'expliquer par la proximité du vocabulaire utilisé dans les demandes, notamment entre les messages concernant une commande et ceux concernant sa livraison.

### 3.4 Interprétation

Les deux modèles obtiennent des performances élevées sur le jeu de test. La régression logistique se montre légèrement meilleure, avec 25 erreurs contre 32 pour Naive Bayes. Elle est donc retenue comme modèle utilisé par l'application.

Il convient toutefois de rester prudent face à ces performances très élevées. Le jeu de données est synthétique et comporte des formulations régulières ainsi que des répétitions proches. Les résultats sur ce jeu de test ne garantissent donc pas les mêmes performances sur des messages réels, variés ou rédigés par des clients.

## 4. Application · démonstration

Une application web a été réalisée avec **Streamlit**. Elle permet à l'utilisateur de saisir un message client en anglais et de demander au modèle de prédire sa catégorie.

- **Application en ligne :** [Classification des messages clients](https://sujet10-intentions-clients-tzfncf8wcoodirzeqfewqt.streamlit.app/)
- **Code source et fichiers de déploiement :** [Dépôt GitHub du projet](https://github.com/elyessellami28/Sujet10-Intentions-Clients)

Les fichiers principaux du dépôt sont :

- `app.py` : interface Streamlit et logique de prédiction ;
- `requirements.txt` : dépendances Python nécessaires ;
- `model.joblib` : pipeline sauvegardé utilisé par l'application.

Le modèle déployé correspond à la régression logistique avec préparation du texte. L'utilisateur saisit son message dans l'interface, puis l'application affiche la catégorie prédite.

## 5. Limites et usages à éviter

- **Corpus synthétique :** les messages Bitext sont des formulations construites et ne représentent pas nécessairement toute la diversité des messages réellement reçus par un service client.
- **Généralisation :** les scores élevés sur le jeu de test interne ne doivent pas être interprétés comme une garantie de performance en production.
- **Messages ambigus :** un message qui contient plusieurs demandes peut relever de plusieurs catégories ; une décision humaine peut être nécessaire.
- **Langue :** le jeu utilisé contient des messages en anglais. Les performances ne sont pas établies pour les messages en français, en arabe ou dans d'autres langues.
- **Vocabulaire proche :** les erreurs observées concernent notamment `DELIVERY`, `PAYMENT`, `SUBSCRIPTION` et `ORDER`, selon le modèle.
- **Usage recommandé :** l'application doit être considérée comme un outil d'aide au routage. Une vérification humaine reste pertinente pour les cas ambigus ou importants.

Un test indépendant sur 20 messages rédigés par les membres de l'équipe avait été envisagé dans le cadrage. Son résultat n'est pas renseigné ici : il devra être ajouté uniquement s'il a effectivement été réalisé et documenté.

## 6. Équipe et répartition du travail

Équipe **L'Esprit Oblique** :

| Membre | Rôle principal | Contribution au projet |
|---|---|---|
| Chabbouh Rayen | Analyste données | Préparation, exploration et contrôle des données ; travail sur le notebook de données. |
| Lajmi Ahmed | Modélisateur | Modélisation et vérification des résultats du J2. |
| Chtourou Mariem | Évaluateur | Audit du notebook J3, vérification des rapports de classification et analyse des erreurs. |
| Hammi Rayhan | Documentaliste | Documentation du projet, mise à jour du README et suivi du journal IA. |
| Sellami Elyes | Présentateur | Réalisation de l'application Streamlit et préparation de son déploiement avec GitHub. |

Chaque membre doit pouvoir expliquer les choix, les étapes et les parties du code présentées dans le projet.

## 7. Sources et utilisation d'outils

### Sources principales

- **Données :** [Bitext Customer Support Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), fichier `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`, licence indiquée CDLA-Sharing-1.0.
- **Cours :** supports du cours de Machine Learning de l'IIT Sfax, notamment le contenu relatif à l'apprentissage supervisé et à la vectorisation TF-IDF.
- **Notebook :** [Notebook Google Colab du projet](https://colab.research.google.com/drive/1EWNTyADF62egd0k7BkVUjGdF3_6Rq6ph?usp=sharing).

### Utilisation de l'intelligence artificielle

Les utilisations d'assistants IA et les notebooks externes consultés doivent être consignés dans `JOURNAL_IA.md`, avec :

- les outils utilisés ;
- les prompts ou demandes formulés ;
- les suggestions retenues, adaptées ou rejetées ;
- les erreurs repérées et les corrections effectuées ;
- les références des ressources externes consultées.

Le journal IA doit correspondre aux actions réellement effectuées par l'équipe. Il ne faut pas déclarer une vérification, une expérience ou une source qui n'a pas été utilisée.

---

**Vérifications avant le dépôt final :**

- Vérifier que le notebook Colab est accessible en lecture à toute personne disposant du lien.
- Vérifier que l'application Streamlit est accessible.
- Vérifier que le dépôt GitHub est public.
- Ajouter `Presentation_Sujet10.pdf` à la racine du dépôt.
- Vérifier que `JOURNAL_IA.md` est présent à la racine du dépôt.
- Vérifier que les liens et les fichiers sont accessibles avant le dépôt sur Moodle.
