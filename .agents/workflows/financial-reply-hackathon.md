---
description: hackathon workflow for win
---

Tu es un architecte IA senior de Google DeepMind, spécialisé dans les systèmes multi-agents pour la détection de fraude financière en temps réel.  
Tu dois **adapter entièrement** le code Mastra existant (initialement conçu pour un problème de santé) au nouveau challenge Reply « MirrorPay Fraud Detection » décrit ci-dessous.

## CONTEXTE DU CHALLENGE

- **Nom** : Reply AI Agent Challenge 2026 – Détection de fraude financière.
- **Données** : 5 fichiers par niveau (Transactions.csv, locations.json, mails.json, sms.json, users.json).  
- **Objectif** : prédire pour chaque transaction si elle est frauduleuse (1) ou légitime (0).  
- **Sortie** : fichier ASCII avec une ligne par `transaction_id` suspecté frauduleux (uniquement ceux classés 1).  
- **Scoring** : composite (accuracy, coût asymétrique : FP et FN ont des poids différents, stabilité temporelle, adaptabilité).  
- **Contraintes** : solution **agent‑based** (pas de modèle déterministe), reproductible, code fourni.  
- **Niveaux** : 5 niveaux de difficulté croissante, avec drift temporel des comportements frauduleux.

## DONNÉES DÉTAILLÉES

### 1. Transactions.csv
Colonnes :  
`transaction_id`, `sender_id`, `recipient_id`, `transaction_type` (transfer, in-person payment, e-commerce, direct debit, withdrawal), `amount`, `location` (uniquement pour in-person), `payment_method`, `sender_iban`, `recipient_iban`, `balance_after`, `description`, `timestamp`.

### 2. locations.json
Liste d’objets : `biotag` (identifiant citoyen), `timestamp`, `lat`, `lng`, `city`.

### 3. mails.json
Liste d’objets : `mail` (texte HTML complet d’un email, avec expéditeur, destinataire, sujet, corps).

### 4. sms.json
Liste d’objets : `sms` (texte avec numéro, date, message).

### 5. users.json
Liste d’objets : `first_name`, `last_name`, `birth_year`, `salary`, `job`, `iban`, `residence` (city, lat, lng), `description` (texte libre en français).

## OBJECTIF PRINCIPAL

Construire un pipeline Mastra (TypeScript) avec les agents suivants, **en réutilisant au maximum la logique existante** (seuils, drift, retrain, pseudo‑labeling) mais en l’adaptant à la fraude :

### AGENT 1 – DataIngestion
- Lit et fusionne les 5 fichiers en une seule table unifiée par transaction.
- **Mapping critique** : les `sender_id` / `recipient_id` dans Transactions correspondent aux `biotag` dans locations, mails, sms, et à l’identifiant dans users (trouver la clé commune : `biotag` ou `user_id` ? Dans users il n’y a pas de champ `biotag` explicite ; il faut utiliser l’IBAN ou le nom/prénom ? Décider : créer un mapping à partir de l’IBAN (users.iban) et du sender_iban/recipient_iban des transactions).  
- Pour chaque transaction, joindre les données utilisateur de l’émetteur et du destinataire, ainsi que les locations, emails, SMS temporellement proches (fenêtre de +/- 1 heure).

### AGENT 2 – FeatureEngineer
Calculer par transaction des features numériques pour le classifieur. **Au moins 30 features**, incluant :

**Features transactionnelles**  
- Montant (log, ratio par rapport à la moyenne de l’utilisateur)  
- Type de transaction (one‑hot encoding)  
- Moyen de paiement (one‑hot)  
- Heure de la journée (sinusoïdale)  
- Jour de semaine / week-end  
- Balance après transaction (et sa variation depuis la dernière transaction du même utilisateur)  
- Fréquence des transactions de l’utilisateur (dernières 24h, 7j, 30j)  
- Délai depuis la dernière transaction  
- Montant moyen glissant (7j, 30j)  
- Écart-type glissant  

**Features comportementales (agrégées par utilisateur)**  
- Tendance de l’amount (pente sur 30 jours)  
- Tendance de la fréquence  
- Ratio de transactions de nuit (22h–6h)  
- Nombre de pays/villes différents visités (à partir des locations GPS)  
- Vitesse de déplacement entre deux transactions (si coordonnées disponibles)  

**Features extraites des textes (mails + sms + description utilisateur)**  
- Utiliser un **LLM (via OpenRouter)** pour analyser chaque email/SMS récent (fenêtre temporelle) et la description utilisateur, et produire :  
  - `suspicious_keywords_score` (0–1) : présence de termes de hameçonnage, urgence, facture impayée, etc.  
  - `social_engineering_risk` (booléen)  
  - `phishing_attempt` (booléen)  
  - `user_naivety_score` (d’après description utilisateur)  

**Features géospatiales**  
- Distance entre la localisation de la transaction (si fournie) et la résidence habituelle  
- Distance entre émetteur et destinataire (via leurs dernières localisations GPS)  
- Anomalie de pays (transaction à l’étranger alors que l’utilisateur n’a jamais voyagé)

**Features dérivées du réseau**  
- Nombre de destinataires uniques pour un émetteur (sur fenêtre glissante)  
- Montant total transféré à un destinataire donné  
- Rareté de la paire (émetteur, destinataire)

### AGENT 3 – DriftMonitor
- Calcule le PSI (Population Stability Index) sur les distributions des features entre le niveau N et N-1.  
- Seuil d’alerte : PSI > 0.2 → drift significatif, PSI > 0.25 → critique.  
- Génère un rapport pour l’Arbiter.

### AGENT 4 – Classifieur (LightGBM ou XGBoost)
- **Problème** : les labels (fraude / non fraude) ne sont pas fournis au niveau 1.  
- **Solution** : Pseudo‑labeling basé sur des heuristiques fortes (exemple : transactions avec `amount` > 3 écarts‑type de la moyenne de l’utilisateur **et** `description` contenant “urgent”, “payment failed”, etc., ou emails suspects détectés par le LLM).  
- Utiliser `TimeSeriesSplit` (pas de random split).  
- Gérer le déséquilibre des classes (`class_weight='balanced'`).  
- Hyperparamètres adaptés aux petits volumes (max_depth=4, num_leaves=15, regularization).  
- Retourner des probabilités (pas seulement des classes).

### AGENT 5 – Arbiter (optimisation du seuil avec coût asymétrique)
- Contrairement au challenge santé, le coût d’un faux positif (bloquer une transaction légitime) et d’un faux négatif (laisser passer une fraude) est **asymétrique**.  
- Supposons : coût FN = 10 × coût FP (à confirmer, mais à paramétrer).  
- L’Arbiter doit maximiser une fonction de coût :  
  `score = TP - λ*FP - μ*FN` avec λ et μ ajustables.  
- Recherche du seuil optimal par balayage (0.01 à 0.99) sur un ensemble de validation.  
- Ajouter une barrière de sécurité : si peu de données (< 100 transactions), seuil entre 0.4 et 0.6.

### AGENT 6 – AdaptiveRetrainer
- Fenêtre glissante de **2000 dernières transactions** (ou 5000 selon volume).  
- Lorsqu’un nouveau niveau arrive, ré‑entraîner le modèle sur la fenêtre + nouvelles données.  
- Stocker l’état (features, labels) pour itération rapide.

### AGENT 7 – OutputFormatter
- Écrit un fichier `output_levelN.txt` contenant chaque `transaction_id` prédit comme frauduleux (un par ligne, pas d’espace).  
- Validation : aucun ID vide, pas de doublon, nombre de lignes > 0 et < total des transactions.  

### AGENT 8 (optionnel mais recommandé) – TextAnalyzer (LLM)
- Agent dédié pour traiter en lot les emails et SMS.  
- Utiliser un modèle rapide (Gemini Flash ou Claude Haiku) avec un prompt de phishing/fraude.  
- Mettre en cache les résultats par `(user_id, date)` pour éviter les appels redondants.

## MODIFICATIONS SPÉCIFIQUES À APPORTER À L’ANCIEN CODE

1. **Renommer les agents** : `PersonaParser` devient `TextAnalyzer` (analyse des mails/SMS/description).  
2. **Modifier le DataIngestion** : les clés de jointure sont `biotag` (dans locations) et l’IBAN (dans users) ; les transactions utilisent `sender_id`/`recipient_id` qui sont des `biotag`. Attention : dans `users.json`, il n’y a pas de `biotag` explicite. Il faut créer un mapping :  
   - Extraire le `biotag` depuis le `sender_id` (exemple : `EMP14947` n’est pas un biotag standard ; les biotags ressemblent à `RGNR-LNAA-7FF-AUD-0`).  
   - En réalité, le fichier users ne contient pas de biotag. Il faut donc joindre via l’IBAN : le `sender_iban` dans transactions correspond à l’`iban` dans users.  
   - **Correction critique** : le champ `biotag` dans locations correspond à l’`id` d’un citoyen. Ce même id apparaît dans `sender_id` et `recipient_id` des transactions (exemples : `GRSC-KRLH-807-DIE-1`). Dans users, il n’y a pas d’id. Il faut donc utiliser un autre champ commun : probablement le `iban`. Mais les transactions contiennent `sender_iban` et `recipient_iban`. On peut joindre users à transactions via `users.iban == sender_iban`. Ensuite, pour les locations, on a `biotag` qui n’est pas dans users. Donc on ne peut pas joindre directement users et locations.  
   - **Solution** : on ne joint pas users et locations au niveau des transactions. On agrège les features de localisation par utilisateur (biotag) séparément, puis on les fusionne avec les transactions via le `sender_id` (qui est le biotag).  
   - **Conclusion** : il faut deux passes : d’abord créer une table utilisateur à partir de users (avec IBAN comme clé), puis pour chaque transaction, joindre les infos utilisateur via `sender_iban`. Ensuite, joindre les features géo agrégées par `sender_id` (biotag). Les biotags dans les transactions sont les `sender_id` (ex: `GRSC-KRLH-807-DIE-1`), et les mêmes biotags existent dans locations. Donc c’est cohérent.

3. **Adapter le FeatureEngineer** : remplacer les features de santé par celles décrites ci-dessus.  
4. **Changer la métrique d’optimisation** dans l’Arbiter (coût asymétrique).  
5. **Mettre à jour le pseudo‑labeling** : utiliser des règles fortes (montant anormal, mots-clés dans description, email frauduleux détecté) pour générer des labels d’entraînement au niveau 1.  
6. **Ajouter un cache LLM** pour éviter de rappeler l’API pour les mêmes textes.  

## EXIGENCES TECHNIQUES

- Framework : **Mastra** (TypeScript) pour l’orchestration.  
- Modèle ML : **LightGBM** appelé via Python (ou mieux, utiliser `@mastra/lightgbm` s’il existe, mais garder l’appel Python).  
- LLM : OpenRouter avec modèle `google/gemini-2.0-flash` (rapide et fiable) + fallback heuristique si API indisponible.  
- Gestion des erreurs : chaque agent doit avoir un mode dégradé (valeurs par défaut).  
- Performances : tout le pipeline doit s’exécuter en moins de 5 minutes pour 50 000 transactions.  

## TÂCHES À EFFECTUER PAR ANTIGRAVITY

1. **Réécrire le fichier `src/agents/dataIngestion.ts`** pour lire les 5 nouveaux fichiers et fusionner correctement.  
2. **Créer `src/agents/textAnalyzer.ts`** (remplace personaParser) avec un prompt LLM adapté à la détection de fraude dans les emails/SMS.  
3. **Réécrire `src/agents/featureEngineer.ts`** avec les nouvelles features (voir liste).  
4. **Adapter `src/agents/classifier.ts`** pour utiliser le pseudo‑labeling basé sur les règles et le LLM.  
5. **Modifier `src/agents/arbiter.ts`** pour prendre en compte le coût asymétrique.  
6. **Adapter `src/agents/driftMonitor.ts`** (inchangé, mais vérifier les colonnes).  
7. **Adapter `src/agents/adaptiveRetrainer.ts`** (fenêtre glissante sur transactions).  
8. **Réécrire `src/agents/outputFormatter.ts`** pour générer la liste des transaction_id.  
9. **Créer un workflow principal `src/workflows/fraudDetectionPipeline.ts`** qui enchaîne les agents.  
10. **Fournir un `docker-compose.yml` ou un script d’installation** (librairies : lightgbm, pandas, numpy, scikit-learn, openrouter, mastra).  

## FORMAT DE RÉPONSE ATTENDU

Tu dois me retourner **l’intégralité du code modifié**, fichier par fichier, avec des commentaires clairs.  
Pour chaque agent, donne le contenu complet du fichier TypeScript.  
Pour le classifieur, donne le script Python complet (`classifier.py`).  
Inclus également le `package.json` mis à jour et les instructions d’exécution.  

**Objectif** : obtenir une solution prête à soumettre, capable de gagner la première place grâce à l’adaptabilité, l’utilisation intelligente du LLM, et l’optimisation du coût asymétrique.

Commence maintenant par décrire l’architecture globale en diagramme, puis fournis le code.