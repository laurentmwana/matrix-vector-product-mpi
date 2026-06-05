Voici le fichier README.md complet et détaillé :

# Produit Matrice-Vecteur avec MPI

## Table des matières

1. [Description](#description)
2. [Fonctionnalités](#fonctionnalités)
3. [Prérequis techniques](#prérequis-techniques)
4. [Installation détaillée](#installation-détaillée)
5. [Architecture du projet](#architecture-du-projet)
6. [Guide d'utilisation](#guide-dutilisation)
7. [Analyse des performances](#analyse-des-performances)
8. [Métriques de performance](#métriques-de-performance)
9. [Dépannage](#dépannage)
10. [Auteurs](#auteurs)

## Description

Ce projet implémente la multiplication d'une matrice carrée par un vecteur en utilisant le paradigme de programmation parallèle MPI (Message Passing Interface). L'objectif est de démontrer les concepts de calcul distribué et d'évaluer les performances du parallélisme sur des matrices de grande taille.

### Principes du calcul parallèle

Le calcul est distribué selon le principe **diviser pour régner** :

1. **Distribution** : La matrice A (n x n) est découpée horizontalement en blocs de lignes
2. **Diffusion** : Le vecteur v est diffusé à tous les processus
3. **Calcul local** : Chaque processus calcule le produit de son bloc de lignes avec le vecteur
4. **Collecte** : Les résultats locaux sont rassemblés pour former le vecteur résultat complet

```

Processus 0 : Lignes 0 à (n/p - 1) × v → segment 0
Processus 1 : Lignes n/p à (2n/p - 1) × v → segment 1
...
Processus p-1 : Lignes restantes × v → segment p-1

```

## Fonctionnalités

### Principales fonctionnalités

- **Multiplication parallèle** : Distribution automatique de la matrice sur p processus MPI
- **Génération automatique** : Création de matrices aléatoires de taille configurable (400 à 3000)
- **Sauvegarde CSV** : Stockage des matrices et vecteurs au format CSV (compatible pandas)
- **Tests de performance** : Suite de tests automatisés avec différentes tailles
- **Métriques complètes** : Calcul du speedup, efficacité, GFLOPS, etc.
- **Analyse pandas** : Export des résultats pour analyse statistique

### Modes d'exécution

| Mode              | Description                                          | Utilisation     |
| ----------------- | ---------------------------------------------------- | --------------- |
| Test unique       | Teste une seule taille de matrice                    | Choix 1 au menu |
| Suite automatique | Teste plusieurs tailles (400, 800, 1200, 1600, 2000) | Choix 2 au menu |
| Visualisation     | Liste les matrices sauvegardées                      | Choix 3 au menu |
| Export            | Exporte les statistiques en CSV                      | Choix 4 au menu |

## Prérequis techniques

### Matériel recommandé

- **Processeur** : Multi-cœurs (pour bénéficier du parallélisme)
- **RAM** : Minimum 4 Go (pour matrices jusqu'à 3000x3000)
- **Espace disque** : 500 Mo pour les données

### Logiciels requis

| Logiciel | Version | Utilité                   |
| -------- | ------- | ------------------------- |
| Python   | 3.8+    | Langage principal         |
| MPI      | 3.x     | Communications parallèles |
| mpi4py   | 3.1+    | Bindings Python pour MPI  |
| NumPy    | 1.21+   | Calculs matriciels        |
| Pandas   | 1.3+    | Gestion des fichiers CSV  |

## Installation détaillée

### 1. Installation de MPI

#### Ubuntu/Debian

```bash
sudo apt update
sudo apt install openmpi-bin libopenmpi-dev
```

#### CentOS/RHEL/Fedora

```bash
sudo dnf install openmpi openmpi-devel
```

#### macOS (avec Homebrew)

```bash
brew install open-mpi
```

#### Windows (WSL2 recommandé)

```bash
# Installer WSL2 puis suivre les instructions Ubuntu
wsl --install
```

### 2. Clonage du projet

```bash
git clone https://github.com/laurentmwana/matrix-vector-product-mpi.git
cd mpi-app
```

### 3. Environnement virtuel Python

```bash
# Créer l'environnement
python -m venv .venv

# Activer l'environnement
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Mettre à jour pip
pip install --upgrade pip
```

### 4. Installation des dépendances

Créer le fichier `requirements.txt` :

```txt
numpy>=1.21.0
mpi4py>=3.1.0
pandas>=1.3.0
```

Puis installer :

```bash
pip install -r requirements.txt
```

### 5. Vérification de l'installation

```bash
# Vérifier MPI
mpirun --version

# Vérifier les packages Python
python -c "import numpy, mpi4py, pandas; print('OK')"
```

## Architecture du projet

```
mpi-app/
│
├── main.py                          # Programme principal
├── analyze_results.py               # Script d'analyse post-exécution
├── requirements.txt                 # Dépendances Python
├── README.md                        # Documentation
│
├── data/                            # Dossier des données (créé automatiquement)
│   ├── matrix_{n}.csv              # Matrices sauvegardées
│   ├── vector_{n}.csv              # Vecteurs sauvegardés
│   ├── performance_{p}procs.csv    # Résultats des tests
│   └── matrices_info.csv           # Métadonnées des matrices
│
└── modules/                         # Modules Python
    ├── __init__.py                  # Initialisation du package
    ├── mpi.py                       # Fonctions MPI (broadcast, scatter, gather)
    ├── compute.py                   # Calculs séquentiel et parallèle
    ├── data_generator.py            # Génération de données aléatoires
    ├── matrix_manager.py            # Gestion des fichiers CSV
    └── performance_metrics.py       # Calcul des métriques de performance
```

### Description des modules

| Module                   | Rôle               | Fonctions principales                                         |
| ------------------------ | ------------------ | ------------------------------------------------------------- |
| `mpi.py`                 | Communications MPI | `get_mpi()`, `broadcast_data()`, `synchronize()`              |
| `compute.py`             | Calculs            | `local_compute()`, `sequential_compute()`, `verify_results()` |
| `data_generator.py`      | Génération         | `generate_matrix_and_vector()`, `get_matrix_info()`           |
| `matrix_manager.py`      | Stockage           | `save_matrix_and_vector()`, `load_matrix_and_vector()`        |
| `performance_metrics.py` | Métriques          | `calculate_metrics()`, `print_detailed_report()`              |

## Guide d'utilisation

### Exécution de base

```bash
# Avec 4 processus MPI
mpirun -np 4 python main.py

# Avec 8 processus
mpirun -np 8 python main.py

# Avec 2 processus sur des hôtes spécifiques
mpirun -host node1,node2 -np 2 python main.py
```

### Menu interactif

```
==================================================
     MULTIPLICATION MATRICE-VECTEUR MPI - TEST DE PERFORMANCE
==================================================

  Nombre de processus MPI : 4
  Tailles disponibles     : 400 a 3000
  Mode : Generation/sauvegarde automatique
==================================================

----------------------------------------
MENU PRINCIPAL
----------------------------------------
  [1] Test avec une seule taille (400 - 3000)
  [2] Suite de tests automatique (400 a 2000)
  [3] Voir les matrices disponibles
  [4] Exporter les infos des matrices en CSV
  [5] Nettoyer les fichiers de donnees
  [6] Quitter
----------------------------------------
```

### Exemple de session

```bash
# 1. Lancer le programme
mpirun -np 4 python main.py

# 2. Choisir l'option 2 pour la suite automatique
Votre choix (1-6): 2

# 3. Observer les résultats
Test n = 400
  Calcul sequentiel... Termine (0.045s)
  Calcul parallele... Termine (0.023s)
  Speedup: 1.96x
  Resultat: Correct

Test n = 800
  Calcul sequentiel... Termine (0.187s)
  Calcul parallele... Termine (0.058s)
  Speedup: 3.22x
  Resultat: Correct

...

# 4. Résultats sauvegardés
Resultats sauvegardes dans:
  - data/performance_4procs.csv
  - data/performance_summary_4procs.csv
```

## Analyse des performances

### Métriques calculées

Le programme calcule automatiquement les métriques suivantes :

#### 1. Temps d'exécution

- **Temps séquentiel (T_seq)** : Multiplication avec NumPy sur un seul processus
- **Temps parallèle (T_par)** : Multiplication distribuée sur p processus

#### 2. Accélération (Speedup)

```
Speedup = T_seq / T_par
```

- Speedup = p → Parallélisme parfait
- Speedup < p → Surcharge de communication
- Speedup > p → Effet super-linéaire (rare)

#### 3. Efficacité parallèle

```
Efficacité = Speedup / p
```

- 80-100% : Excellent
- 60-80% : Bien
- 40-60% : Acceptable
- < 40% : À améliorer

#### 4. GFLOPS (Giga Floating Point Operations Per Second)

```
GFLOPS = (2 × n²) / (temps × 10⁹)
```

- n² multiplications + n² additions = 2n² opérations

#### 5. Surcharge parallèle

```
Surcharge = (T_par × p) - T_seq
```

### Exemple de rapport de performance

```
================================================================================
                          RAPPORT DETAILLE DES PERFORMANCES
================================================================================

PARAMETRES:
  Taille de la matrice       : 1600 x 1600
  Nombre de processus        : 4

TEMPS D'EXECUTION:
  Temps sequentiel (NumPy)   : 0.7523 secondes
  Temps parallele (MPI)      : 0.2341 secondes
  Gain de temps absolu       : 0.5182 secondes
  Surcharge parallele        : 0.1841 secondes

ACCELERATION ET EFFICACITE:
  Speedup (acceleration)     : 3.21x
  Efficacite parallele       : 80.3%

PERFORMANCE BRUTE:
  Sequentiel (GFLOPS)        : 6.81
  Parallele (GFLOPS)         : 21.88

EVALUATION: EXCELLENT
  Tres bonne efficacite parallele
  Scalabilite quasi-lineaire
================================================================================
```

### Interprétation des résultats

| Speedup | Efficacité | Interprétation                    |
| ------- | ---------- | --------------------------------- |
| 3.8-4.0 | 95-100%    | Parallélisme quasi-parfait        |
| 3.2-3.8 | 80-95%     | Très bonne scalabilité            |
| 2.4-3.2 | 60-80%     | Bonne scalabilité                 |
| 1.6-2.4 | 40-60%     | Scalabilité acceptable            |
| < 1.6   | < 40%      | Surcharge de communication élevée |

## Métriques de performance

### Fichiers CSV générés

#### 1. `performance_{p}procs.csv` - Résultats complets

```csv
size,sequential_time,parallel_time,speedup,efficiency,time_saved,overhead,gflops_sequential,gflops_parallel
400,0.045,0.023,1.96,0.49,0.022,0.047,7.11,13.91
800,0.187,0.058,3.22,0.81,0.129,0.045,6.84,22.07
1200,0.421,0.112,3.76,0.94,0.309,0.027,6.84,25.71
```

#### 2. `performance_summary_{p}procs.csv` - Résumé

```csv
size,sequential_time,parallel_time,speedup,efficiency
400,0.045,0.023,1.96,0.49
800,0.187,0.058,3.22,0.81
1200,0.421,0.112,3.76,0.94
```

#### 3. `matrices_info.csv` - Métadonnées

```csv
size,memory_mb,dtype,min_value,max_value,mean_value,std_value
400,1.22,int64,0,99,49.5,28.9
800,4.88,int64,0,99,49.8,28.7
```

### Analyse avec pandas

```python
import pandas as pd

# Charger les résultats
df = pd.read_csv('data/performance_4procs.csv')

# Afficher les statistiques
print(df.describe())

# Tracer l'accélération
import matplotlib.pyplot as plt
plt.plot(df['size'], df['speedup'], 'o-')
plt.xlabel('Taille de la matrice')
plt.ylabel('Speedup')
plt.title('Accélération parallèle')
plt.grid(True)
plt.show()

# Trouver la taille optimale
best = df.loc[df['speedup'].idxmax()]
print(f"Meilleure accélération: {best['size']} -> {best['speedup']:.2f}x")

# Calculer l'efficacité moyenne
print(f"Efficacité moyenne: {df['efficiency'].mean():.1%}")
```

## Dépannage

### Erreurs courantes

#### 1. `mpi4py.MPI.Exception: Invalid rank`

**Cause** : Nombre de processus ne divisant pas exactement la taille
**Solution** : Utiliser un nombre de processus qui divise n ou ajuster le code

```python
# Le code gère automatiquement les restes
local_rows = n // size
# Le dernier processus peut avoir moins de lignes
```

#### 2. `ModuleNotFoundError: No module named 'mpi4py'`

**Cause** : mpi4py non installé
**Solution** :

```bash
pip install mpi4py
# ou
conda install mpi4py
```

#### 3. `FileNotFoundError: data/matrix_400.csv`

**Cause** : Fichiers de données inexistants
**Solution** : Le programme génère automatiquement les fichiers manquants

#### 4. Problèmes de mémoire pour grandes matrices

**Cause** : RAM insuffisante pour matrice dense
**Solution** :

- Réduire la taille (max recommandé : 3000)
- Utiliser des matrices sparses (non implémenté)
- Augmenter la RAM ou utiliser plusieurs nœuds

### Vérification de l'environnement MPI

```bash
# Tester MPI
mpirun -np 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank())"

# Vérifier les versions
python --version
mpirun --version
pip show mpi4py numpy pandas
```

### Performances optimales

| Facteur          | Recommandation                            |
| ---------------- | ----------------------------------------- |
| Taille matrice   | n ≥ 1000 pour voir accélération           |
| Nombre processus | Diviseur de n (4, 8, 16)                  |
| Type de données  | Utiliser float64 pour meilleure précision |
| Nœuds            | Matrices n>2000 utiliser plusieurs nœuds  |

## Auteurs

- **Laurent Mwana** - _Développement initial_ - [GitHub](https://github.com/laurentmwana)

## Licence

Ce projet est sous licence MIT - voir le fichier [LICENSE](LICENSE) pour plus de détails.

## Références

- [MPI Forum](https://www.mpi-forum.org/)
- [mpi4py Documentation](https://mpi4py.readthedocs.io/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

---

**Note importante** : Pour des matrices de très grande taille (> 5000), considérez l'utilisation de formats de matrice sparse ou de calcul GPU avec CUDA.
