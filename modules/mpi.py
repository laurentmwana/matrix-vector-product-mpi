#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module de gestion des communications MPI
Fournit des fonctions pour les opérations MPI courantes
"""

import numpy as np
from mpi4py import MPI


def get_mpi():
    """
    Retourne le communicateur MPI, le rang et la taille

    Returns:
        tuple: (comm, rank, size) où:
            - comm: communicateur MPI
            - rank: rang du processus (0 à size-1)
            - size: nombre total de processus
    """
    comm = MPI.COMM_WORLD
    return comm, comm.Get_rank(), comm.Get_size()


def synchronize(comm):
    """
    Synchronise tous les processus MPI

    Args:
        comm: Communicateur MPI
    """
    comm.Barrier()


def broadcast_data(comm, data, root=0):
    """
    Diffuse des données de root à tous les processus

    Args:
        comm: Communicateur MPI
        data: Données à diffuser (None pour les processus non-root)
        root: Rang du processus qui envoie les données

    Returns:
        Données diffusées à tous les processus
    """
    return comm.bcast(data, root=root)


def scatter_matrix(comm, A, root=0):
    """
    Distribue une matrice à tous les processus (distribution par lignes)

    Args:
        comm: Communicateur MPI
        A: Matrice à distribuer (seulement sur root)
        root: Rang du processus qui possède la matrice complète

    Returns:
        A_local: Sous-matrice locale pour chaque processus
    """
    size = comm.Get_size()
    rank = comm.Get_rank()

    if rank == root:
        n_rows, n_cols = A.shape
        local_rows = n_rows // size

        # Convertir la matrice en buffer 1D pour le scatter
        A_flat = A.flatten()

        # Préparer les tailles et déplacements pour chaque processus
        sendcounts = [local_rows * n_cols] * size
        # Ajuster pour le dernier processus si la division n'est pas exacte
        sendcounts[-1] = n_rows * n_cols - sum(sendcounts[:-1])

        displacements = [0] * size
        for i in range(1, size):
            displacements[i] = displacements[i-1] + sendcounts[i-1]

        # Buffer pour la réception locale
        A_local_flat = np.empty(local_rows * n_cols, dtype=A.dtype)

        # Scatter avec les paramètres appropriés
        comm.Scatterv([A_flat, sendcounts, displacements, MPI.DOUBLE],
                      A_local_flat, root=root)

        # Reshaper en matrice 2D
        A_local = A_local_flat.reshape(local_rows, n_cols)
    else:
        # Pour les autres processus, déterminer le nombre de lignes
        n_rows = comm.bcast(A.shape[0] if rank == root else None, root=root)
        n_cols = comm.bcast(A.shape[1] if rank == root else None, root=root)
        local_rows = n_rows // size

        # Buffer pour la réception
        A_local_flat = np.empty(local_rows * n_cols, dtype=np.float64)
        comm.Scatterv(None, A_local_flat, root=root)
        A_local = A_local_flat.reshape(local_rows, n_cols)

    return A_local


def gather_results(comm, local_result, root=0):
    """
    Rassemble les résultats locaux de tous les processus sur root

    Args:
        comm: Communicateur MPI
        local_result: Résultat local de chaque processus
        root: Rang du processus qui collecte les résultats

    Returns:
        result: Résultat complet sur root, None sur les autres processus
    """
    size = comm.Get_size()
    rank = comm.Get_rank()

    if rank == root:
        n = local_result.shape[0] * size
        result = np.empty(n, dtype=local_result.dtype)
        comm.Gather(local_result, result, root=root)
    else:
        result = None
        comm.Gather(local_result, None, root=root)

    return result
