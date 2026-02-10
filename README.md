# Machine Learning Graph Airports

Ce projet explore l'application des **Graph Neural Networks (GNN)** sur le réseau mondial des aéroports. Il propose une architecture multi-tâches capable d'apprendre simultanément la structure du graphe et les attributs des nœuds pour détecter des anomalies dans les données (erreurs de population, localisation erronée).

## Fonctionnalités et Tâches

Le modèle ne se contente pas d'une seule prédiction, il résout **4 problèmes simultanément** :

1.  **Classification de Nœuds (Pays)** 
    * **Objectif :** Prédire le pays d'un aéroport en fonction de ses connexions.
    * **Utilité :** Détecter si un aéroport est mal localisé (ex: un aéroport connecté uniquement à des villes françaises mais labellisé "Allemagne").

2.  **Régression de Nœuds (Population)** 
    * **Objectif :** Estimer la population de la ville desservie.
    * **Utilité :** Repérer les erreurs de saisie (ex: une population de 10 000 habitants pour une capitale).

3.  **Prédiction de Liens (Structure)** 
    * **Objectif :** Reconstruire les routes aériennes masquées.
    * **Utilité :** Comprendre la topologie du réseau et vérifier la cohérence des vols existants.

4.  **Détection d'Anomalies**
    * **Approche :** Utilise les erreurs de reconstruction des trois tâches précédentes pour calculer un **score d'anomalie** global. Les aéroports ayant un comportement atypique (fort écart entre prédiction et observation) sont signalés.

## Modèles et Architecture

Le projet compare plusieurs approches (Benchmark) :

* **Baseline GCN :** Un Graph Convolutional Network standard (référence).
* **Improved GAT :** Un Graph Attention Network avec têtes d'attention multiples pour mieux capturer l'importance des voisins.
* **Anomaly-Guided Learning :** Une méthode hybride où la perte (loss) combine classification, régression et structure pour guider l'apprentissage vers les données normales.

## Installation et Utilisation

```bash
# Installation des dépendances
pip install -r requirements.txt

# Lancement de l'entraînement et des tests
python main.py
```