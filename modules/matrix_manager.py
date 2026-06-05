"""
Module de gestion des fichiers pour sauvegarder/charger les matrices au format CSV
Utilise pandas pour une manipulation facile
"""

import numpy as np
import os
import pandas as pd


def ensure_data_directory():
    """
    Crée le dossier data s'il n'existe pas

    Returns:
        bool: True si le dossier existe/créé, False sinon
    """
    if not os.path.exists("data"):
        os.makedirs("data")
        print("  Dossier 'data' cree")
        return True
    return True


def save_matrix_and_vector(A, v, n, rank=0):
    """
    Sauvegarde la matrice et le vecteur dans des fichiers CSV

    Args:
        A: Matrice à sauvegarder (numpy array)
        v: Vecteur à sauvegarder (numpy array)
        n: Taille (pour le nom du fichier)
        rank: Rang MPI (seul rank 0 sauvegarde)

    Returns:
        bool: True si la sauvegarde a réussi
    """
    if rank == 0 and A is not None and v is not None:
        ensure_data_directory()

        # Sauvegarde de la matrice en CSV
        df_matrix = pd.DataFrame(A)
        df_matrix.to_csv(f"data/matrix_{n}.csv", index=False, header=False)

        # Sauvegarde du vecteur en CSV
        df_vector = pd.DataFrame(v)
        df_vector.to_csv(f"data/vector_{n}.csv", index=False, header=False)

        print(f"  Fichiers sauvegardes:")
        print(f"    - data/matrix_{n}.csv")
        print(f"    - data/vector_{n}.csv")

        return True
    return False


def load_matrix_and_vector(n, rank=0):
    """
    Charge une matrice et un vecteur depuis des fichiers CSV avec pandas

    Args:
        n: Taille de la matrice
        rank: Rang MPI

    Returns:
        tuple: (A, v) ou (None, None) si non trouvés
            A: Matrice numpy (n x n)
            v: Vecteur numpy (n)
    """
    if rank == 0:
        try:
            # Chargement de la matrice avec pandas
            df_matrix = pd.read_csv(f"data/matrix_{n}.csv", header=None)
            A = df_matrix.values.astype(np.int64)

            # Chargement du vecteur avec pandas
            df_vector = pd.read_csv(f"data/vector_{n}.csv", header=None)
            v = df_vector.values.flatten().astype(np.int64)

            print(f"  Chargement depuis data/matrix_{n}.csv")
            print(f"    Matrice: {A.shape[0]} x {A.shape[1]}")
            print(f"    Vecteur: {v.shape[0]}")
            return A, v
        except FileNotFoundError:
            print(f"  Fichiers non trouves pour n={n}")
            return None, None
    else:
        return None, None


def list_available_matrices(rank=0):
    """
    Liste toutes les matrices disponibles dans le dossier data

    Args:
        rank: Rang MPI

    Returns:
        list: Liste des tailles disponibles
    """
    if rank == 0:
        if not os.path.exists("data"):
            return []

        matrices = set()
        for f in os.listdir("data"):
            if f.startswith("matrix_") and f.endswith(".csv"):
                try:
                    size = int(f.replace("matrix_", "").replace(".csv", ""))
                    matrices.add(size)
                except ValueError:
                    continue

        return sorted(matrices)
    return []


def delete_matrix_files(n, rank=0):
    """
    Supprime les fichiers CSV d'une matrice spécifique

    Args:
        n: Taille de la matrice
        rank: Rang MPI

    Returns:
        int: Nombre de fichiers supprimés
    """
    if rank == 0:
        files_to_delete = [
            f"data/matrix_{n}.csv",
            f"data/vector_{n}.csv"
        ]

        deleted = 0
        for f in files_to_delete:
            if os.path.exists(f):
                os.remove(f)
                deleted += 1

        if deleted > 0:
            print(f"  Fichiers supprimes pour n={n}")
        return deleted
    return 0


def save_performance_results_csv(results, filename="performance_results.csv", rank=0):
    """
    Sauvegarde les résultats de performance au format CSV avec pandas

    Args:
        results: Liste de tuples (taille, dict_metrics)
        filename: Nom du fichier CSV
        rank: Rang MPI

    Returns:
        bool: True si la sauvegarde a réussi
    """
    if rank == 0 and results:
        ensure_data_directory()

        # Convertir les résultats en DataFrame pandas
        data = []
        for size, metrics in results:
            row = {
                'size': size,
                'num_processes': metrics.get('num_processes', ''),
                'sequential_time': metrics.get('sequential_time', ''),
                'parallel_time': metrics.get('parallel_time', ''),
                'speedup': metrics.get('speedup', ''),
                'efficiency': metrics.get('efficiency', ''),
                'time_saved': metrics.get('time_saved', ''),
                'overhead': metrics.get('overhead', '')
            }

            # Ajouter les métriques optionnelles
            if 'communication_ratio' in metrics:
                row['communication_ratio'] = metrics['communication_ratio']
                row['computation_ratio'] = metrics['computation_ratio']
            if 'gflops_sequential' in metrics:
                row['gflops_sequential'] = metrics['gflops_sequential']
                row['gflops_parallel'] = metrics['gflops_parallel']

            data.append(row)

        df = pd.DataFrame(data)
        df.to_csv(f"data/{filename}", index=False)

        print(f"  Resultats sauvegardes dans data/{filename}")
        print(f"    DataFrame: {df.shape[0]} lignes, {df.shape[1]} colonnes")
        return True
    return False


def load_performance_results_csv(filename="performance_results.csv", rank=0):
    """
    Charge les résultats de performance depuis un fichier CSV avec pandas

    Args:
        filename: Nom du fichier CSV
        rank: Rang MPI

    Returns:
        pandas.DataFrame: DataFrame contenant les résultats ou None
    """
    if rank == 0:
        try:
            df = pd.read_csv(f"data/{filename}")
            print(f"  Resultats charges depuis data/{filename}")
            print(f"    DataFrame: {df.shape[0]} lignes, {df.shape[1]} colonnes")
            return df
        except FileNotFoundError:
            print(f"  Fichier data/{filename} non trouve")
            return None
    return None


def get_matrix_info_dataframe(n, rank=0):
    """
    Retourne un DataFrame avec les informations statistiques d'une matrice

    Args:
        n: Taille de la matrice
        rank: Rang MPI

    Returns:
        pandas.DataFrame: DataFrame contenant les statistiques
    """
    if rank == 0:
        A, v = load_matrix_and_vector(n, rank)
        if A is not None:
            info = {
                'size': [n],
                'memory_mb': [A.nbytes / 1024**2],
                'dtype': [str(A.dtype)],
                'min_value': [np.min(A)],
                'max_value': [np.max(A)],
                'mean_value': [np.mean(A)],
                'std_value': [np.std(A)]
            }
            return pd.DataFrame(info)
    return None


def export_all_matrices_info(rank=0):
    """
    Exporte un rapport CSV avec les informations de toutes les matrices disponibles

    Args:
        rank: Rang MPI

    Returns:
        pandas.DataFrame: DataFrame avec les informations
    """
    if rank == 0:
        matrices = list_available_matrices(rank)
        all_info = []

        for n in matrices:
            A, v = load_matrix_and_vector(n, rank)
            if A is not None:
                info = {
                    'size': n,
                    'memory_mb': A.nbytes / 1024**2,
                    'dtype': str(A.dtype),
                    'min_value': np.min(A),
                    'max_value': np.max(A),
                    'mean_value': np.mean(A),
                    'std_value': np.std(A)
                }
                all_info.append(info)

        if all_info:
            df = pd.DataFrame(all_info)
            df.to_csv("data/matrices_info.csv", index=False)
            print(f"  Rapport sauvegarde dans data/matrices_info.csv")
            return df

    return None
