# Produit Matrice-Vecteur avec MPI

## Description

Multiplication d'une matrice carrée par un vecteur en parallèle avec MPI.

## Installation MPI

Sur Ubuntu/Debian :

sudo apt install openmpi-bin libopenmpi-dev

## Installation du projet

1. Cloner le depot

git clone https://github.com/laurentmwana/matrix-vector-product-mpi.git
cd mpi-app

2. Creer un environnement virtuel

python -m venv .venv
source .venv/bin/activate

3. Installer les dependances

pip install -r requirements.txt

## Utilisation

mpiexec -n 4 python main.py

## Modes

- Mode 1 : Generation aleatoire de donnees
- Mode 2 : Saisie manuelle (entiers uniquement)

## Structure

```
main.py # Programme principal
modules/ # Modules MPI, donnees, calcul, io
test_mpi.py # Tests
```
