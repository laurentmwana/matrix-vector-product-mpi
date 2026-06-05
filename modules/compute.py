#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module de calcul pour la multiplication matrice-vecteur
"""

import numpy as np
import time


def local_compute(A_local, v):
    """
    Calcule le produit matrice-vecteur local (A_local * v)

    Args:
        A_local: Matrice locale (sous-ensemble de lignes)
        v: Vecteur complet

    Returns:
        numpy.ndarray: Résultat local du produit matrice-vecteur
    """
    return A_local @ v


def sequential_compute(A, v):
    """
    Calcule le produit matrice-vecteur séquentiel avec NumPy et mesure le temps

    Args:
        A: Matrice complète
        v: Vecteur

    Returns:
        tuple: (resultat, temps_execution) où:
            - resultat: Résultat du calcul
            - temps_execution: Temps d'exécution en secondes
    """
    start_time = time.time()
    result = A @ v
    end_time = time.time()
    return result, end_time - start_time


def verify_results(parallel_result, sequential_result, rtol=1e-10, atol=1e-10):
    """
    Vérifie si les résultats parallèle et séquentiel sont identiques

    Args:
        parallel_result: Résultat du calcul parallèle
        sequential_result: Résultat du calcul séquentiel
        rtol: Tolérance relative
        atol: Tolérance absolue

    Returns:
        bool: True si les résultats sont équivalents
    """
    return np.allclose(parallel_result, sequential_result, rtol=rtol, atol=atol)


def compute_flops(n):
    """
    Calcule le nombre d'opérations flottantes pour une matrice n x n

    Args:
        n: Taille de la matrice

    Returns:
        int: Nombre d'opérations (multiplications + additions)
    """
    return 2 * n * n
