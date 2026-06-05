"""
Module de génération de données aléatoires pour les matrices et vecteurs
"""

import numpy as np
import os


def generate_matrix_and_vector(n, rank=0, min_val=0, max_val=100):
    """
    Génère une matrice et un vecteur aléatoires de taille n

    Args:
        n: Taille de la matrice (n x n)
        rank: Rang MPI (0 pour générer, les autres processus ne font rien)
        min_val: Valeur minimale des entiers aléatoires
        max_val: Valeur maximale des entiers aléatoires

    Returns:
        tuple: (A, v) où:
            - A: Matrice n x n
            - v: Vecteur de taille n
            Retourne (None, None) pour rank != 0
    """
    if rank == 0:
        print(f"\n[GENERATION] Creation d'une matrice {n}x{n}...")

        # Génération avec des entiers pour éviter les problèmes de précision
        A = np.random.randint(min_val, max_val, (n, n)).astype(np.int64)
        v = np.random.randint(min_val, max_val, n).astype(np.int64)

        print(f"  Matrice generee: {n} x {n}")
        print(f"  Memoire utilisee: {A.nbytes / 1024**2:.2f} MB")

        return A, v
    else:
        return None, None


def generate_test_matrices(sizes, rank=0):
    """
    Génère plusieurs matrices de test de différentes tailles

    Args:
        sizes: Liste des tailles à générer
        rank: Rang MPI

    Returns:
        dict: Dictionnaire {taille: (A, v)} ou None pour rank != 0
    """
    if rank == 0:
        matrices = {}
        for n in sizes:
            A, v = generate_matrix_and_vector(n, rank)
            matrices[n] = (A, v)
        return matrices
    return None


def get_matrix_info(A):
    """
    Retourne les informations statistiques sur une matrice

    Args:
        A: Matrice numpy

    Returns:
        dict: Dictionnaire contenant:
            - shape: Dimensions de la matrice
            - size: Taille (n)
            - memory_mb: Mémoire utilisée en MB
            - dtype: Type de données
            - min_value: Valeur minimale
            - max_value: Valeur maximale
            - mean_value: Valeur moyenne
            - std_value: Ecart-type
    """
    return {
        'shape': A.shape,
        'size': A.shape[0],
        'memory_mb': A.nbytes / 1024**2,
        'dtype': str(A.dtype),
        'min_value': np.min(A),
        'max_value': np.max(A),
        'mean_value': np.mean(A),
        'std_value': np.std(A)
    }
