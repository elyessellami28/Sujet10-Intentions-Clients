# JOURNAL_IA.md — Journal d’utilisation de l’intelligence artificielle

**Projet :** Sujet 10 — Intentions des messages clients  
**Équipe :** L’Esprit Oblique  
**Établissement :** IIT Sfax  
**Année universitaire :** 2026–2027

## 1. Objectif du journal

Ce document présente de manière transparente l’utilisation des outils d’intelligence artificielle pendant la réalisation du projet de Machine Learning.

Les outils IA ont été utilisés comme assistants pour comprendre, organiser, relire, déboguer et documenter certaines étapes. Ils ne remplacent ni l’analyse des données, ni l’exécution des expériences, ni la vérification humaine des résultats.

Outils principalement utilisés :
- **ChatGPT**
- **Claude**

## 2. Principes d’utilisation

L’équipe a appliqué les principes suivants :

1. Les suggestions générées par l’IA sont considérées comme des propositions à vérifier.
2. Les résultats numériques doivent provenir des sorties réellement exécutées dans les notebooks.
3. Aucun score, tableau ou résultat expérimental ne doit être inventé par un outil IA.
4. Le code proposé doit être compris, exécuté et vérifié avant d’être conservé.
5. Les informations documentées doivent rester cohérentes avec le notebook et le dépôt du projet.
6. Les décisions finales et la responsabilité du travail appartiennent aux membres de l’équipe.

## 3. Utilisations de ChatGPT

### 3.1 Compréhension et cadrage du projet

ChatGPT a servi à clarifier la problématique de classification des intentions des messages clients, à distinguer la variable cible des variables explicatives et à organiser les étapes attendues du projet.

**Exemples de demandes :**
- Expliquer comment transformer le besoin métier en problème de classification supervisée.
- Aider à organiser les étapes du travail selon les jalons du cours.
- Clarifier la différence entre `category`, `intent`, `instruction` et `response`.

**Vérification humaine :** les choix retenus ont été confrontés au sujet, au dataset et aux consignes du cours.

### 3.2 Exploration et préparation des données

ChatGPT a été utilisé comme aide à la réflexion pour examiner les contrôles de qualité nécessaires et comprendre certaines opérations de nettoyage.

**Exemples de demandes :**
- Proposer des contrôles de valeurs manquantes et de lignes inutilisables.
- Expliquer la détection des doublons exacts et normalisés.
- Aider à comprendre le masquage des marqueurs `{{...}}` et des nombres longs.
- Expliquer pourquoi il faut contrôler les conflits d’étiquettes.
- Clarifier l’intérêt d’une séparation stratifiée entraînement/test.

**Vérification humaine :** les transformations ont été exécutées dans le notebook et les effectifs ont été contrôlés à partir des sorties.

### 3.3 Prévention des fuites de données

ChatGPT a aidé à examiner le risque de fuite d’information associé aux colonnes disponibles.

Les points discutés :
- `intent` est exclue des variables explicatives, car elle décrit plus finement le type de demande et peut révéler directement la cible `category`.
- `response` est exclue, car elle correspond à une étape postérieure au routage.
- `flags` est exclue, car elle ne constitue pas le contenu textuel à classifier.
- Le contrôle de chevauchement entre les textes préparés d’entraînement et de test est nécessaire.

**Vérification humaine :** les colonnes utilisées et le contrôle de chevauchement ont été examinés dans le notebook final.

### 3.4 Modélisation et évaluation

ChatGPT a servi à expliquer les notions utilisées dans la comparaison des modèles :
- baseline majoritaire ;
- représentation TF-IDF ;
- régression logistique ;
- Naive Bayes ;
- Accuracy ;
- F1-macro ;
- matrice de confusion et analyse des erreurs.

Il a également aidé à structurer l’interprétation comparative des résultats.

**Vérification humaine :** les métriques rapportées dans le README et la présentation ont été comparées aux sorties exécutées du notebook.

### 3.5 Documentation et communication

ChatGPT a aidé à :
- structurer le README ;
- améliorer la formulation des explications méthodologiques ;
- organiser le journal IA ;
- préparer les éléments de présentation du projet ;
- rendre les explications plus claires et cohérentes.

Les formulations finales sont relues par l’équipe avant remise.

## 4. Utilisations de Claude

Claude a été utilisé comme outil complémentaire, notamment pour la relecture et l’amélioration de certains éléments techniques et documentaires.

Les interventions rapportées pendant le projet comprennent :

### 4.1 Amélioration des contrôles de doublons

Claude a aidé à revoir la logique de détection des doublons après normalisation des messages, notamment en tenant compte des marqueurs et des nombres longs.

**Contrôle effectué :** les résultats de déduplication ont été comparés aux sorties du notebook.

### 4.2 Analyse des caractéristiques des données

Claude a aidé à organiser l’analyse des marqueurs présents dans les messages et des nombres longs, ainsi qu’à rendre les observations plus lisibles.

**Contrôle effectué :** les proportions et effectifs ont été comparés aux résultats affichés dans les cellules exécutées.

### 4.3 Préparation du texte et pipeline

Claude a contribué à la réflexion autour de la fonction de préparation du texte et de son intégration dans le pipeline de traitement.

Les opérations concernées incluent :
- masquage des marqueurs `{{...}}` ;
- remplacement des nombres de cinq chiffres ou plus ;
- conversion en minuscules ;
- normalisation des espaces.

**Contrôle effectué :** le pipeline a été exécuté et vérifié dans l’environnement du projet.

### 4.4 Encodage et séparation des données

Claude a aidé à revoir l’organisation de l’encodage des étiquettes et les contrôles de séparation entraînement/test.

**Contrôle effectué :** les dimensions des ensembles et l’absence de chevauchement ont été vérifiées dans les notebooks.

### 4.5 Documentation

Claude a également été utilisé pour relire, clarifier et structurer certaines explications techniques et documentaires.

## 5. Exemple concret de vérification et de correction d’une erreur liée à l’IA

Pendant la préparation de la documentation, une valeur incorrecte a été reprise dans une formulation assistée par IA concernant le nombre de messages contenant des nombres de cinq chiffres ou plus.

Une première formulation indiquait **0 message**, alors que l’analyse exécutée dans le notebook affichait **1 074 messages**.

L’équipe a identifié cette incohérence en comparant la formulation avec les résultats réels de l’exploration des données.

**Correction apportée :**
- Valeur incorrecte dans la formulation précédente : `0`.
- Valeur confirmée par le notebook : `1 074`.
- La documentation a été corrigée pour reprendre la valeur issue de l’exécution.

**Leçon retenue :** une réponse générée par une IA ne constitue pas une source de vérité pour les résultats numériques. Les sorties du notebook restent la référence.

## 6. Assistance au développement de l’application

Les assistants IA ont également servi à comprendre et résoudre des difficultés liées à l’application Streamlit et au chargement du modèle sérialisé.

Un problème rencontré concernait le chargement de `model.joblib` : la fonction personnalisée de nettoyage du texte n’était pas retrouvée au moment du chargement.

La solution appliquée a consisté à définir dans `app.py`, avant le chargement du modèle, la fonction de nettoyage portant le même nom que celle utilisée lors de la sérialisation.

Fonction concernée :

```python
def nettoyer_texte(textes):
    s = textes.str.replace(r'\{\{[^}]*\}\}', ' champ ', regex=True)
    s = s.str.replace(r'\d{5,}', ' nombre ', regex=True)
    return s.str.lower().str.split().str.join(' ')
```

**Contrôle effectué :** l’application a été lancée localement avec Streamlit, puis déployée. Des messages de test ont été saisis pour observer les catégories prédites.

Une prédiction incorrecte sur une formulation libre a également rappelé que le modèle ne doit pas être présenté comme infaillible et que la démonstration doit être interprétée avec prudence.

## 7. Exemples de vérifications humaines

Les contrôles suivants ont été réalisés dans les notebooks ou lors des essais de l’application :

- Vérification des dimensions des ensembles préparés : 19 056 exemples d’entraînement et 4 764 exemples de test.
- Vérification de l’absence de textes préparés communs entre train et test.
- Vérification des rapports de classification sur les 11 catégories.
- Vérification du nombre total d’erreurs des modèles.
- Vérification de la cohérence entre les résultats individuels et le tableau comparatif.
- Exécution des notebooks et contrôle de l’absence d’erreur d’exécution.
- Lancement de l’application Streamlit et essais de saisie.

Les exemples et résultats exacts doivent être consultés dans les sorties du notebook final.

## 8. Limites de l’assistance IA

L’utilisation de ChatGPT et Claude présente certaines limites :

- Une réponse générée peut être incorrecte, incomplète ou inadaptée au contexte.
- Une suggestion de code peut nécessiter des corrections avant exécution.
- Une interprétation proposée ne constitue pas une preuve expérimentale.
- Un outil IA ne peut pas garantir que le modèle généralisera à des messages réels.
- Les informations de documentation doivent être comparées aux fichiers effectivement remis.

Pour ces raisons, l’équipe a conservé la responsabilité de l’exécution, de la vérification et des décisions finales.

## 9. Bilan

Les outils d’intelligence artificielle ont apporté une assistance à la compréhension, à la programmation, au débogage, à l’analyse et à la documentation du projet.

Ils ont facilité certaines tâches, mais les résultats présentés sont fondés sur les traitements et les évaluations exécutés dans les notebooks. La validation finale et la responsabilité académique restent celles de l’équipe **L’Esprit Oblique**.

---

**Note de transparence :** ce journal décrit les usages et vérifications rapportés pendant le projet. Il ne constitue pas un historique automatique exhaustif des conversations avec les outils IA. Toute demande ou intervention supplémentaire doit être ajoutée si elle a effectivement contribué au travail final.
