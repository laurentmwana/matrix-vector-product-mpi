#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Programme principal de multiplication matrice-vecteur avec MPI
Utilise exclusivement CSV et pandas pour la gestion des données
"""

import numpy as np
import time
import sys
import os
import pandas as pd

# Ajouter le chemin pour les imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.mpi import get_mpi, broadcast_data, synchronize
from modules.compute import sequential_compute, verify_results
from modules.data_generator import generate_matrix_and_vector, get_matrix_info
from modules.matrix_manager import (
    load_matrix_and_vector, save_matrix_and_vector,
    list_available_matrices, ensure_data_directory,
    delete_matrix_files, save_performance_results_csv,
    load_performance_results_csv, get_matrix_info_dataframe,
    export_all_matrices_info
)
from modules.performance_metrics import (
    PerformanceMetrics, print_detailed_report,
    print_comparison_table, print_header, save_metrics_to_csv
)


def run_parallel_computation(comm, rank, size, A, v):
    """
    Exécute la multiplication parallèle et retourne le résultat et les métriques

    Args:
        comm: Communicateur MPI
        rank: Rang du processus
        size: Nombre total de processus
        A: Matrice complète (sur rank 0)
        v: Vecteur (sur rank 0)

    Returns:
        tuple: (resultat, metrics) où:
            - resultat: Résultat du calcul parallèle (sur rank 0)
            - metrics: Objet PerformanceMetrics avec les mesures
    """
    n = A.shape[0]
    local_rows = n // size

    metrics = PerformanceMetrics()
    metrics.size = n
    metrics.num_processes = size

    # Synchronisation pour mesure précise
    synchronize(comm)
    start_time = time.time()

    # Phase 1: Broadcast du vecteur
    comm_start = time.time()
    v = broadcast_data(comm, v, root=0)
    comm_end = time.time()
    if rank == 0:
        metrics.communication_time = comm_end - comm_start

    # Phase 2: Distribution de la matrice
    scatter_start = time.time()

    if rank == 0:
        # Diviser A en morceaux pour distribution
        A_chunks = [A[i*local_rows:(i+1)*local_rows].astype(np.float64)
                    for i in range(size)]
        # Ajuster le dernier chunk si nécessaire
        if len(A_chunks[-1]) == 0:
            A_chunks[-1] = np.empty((0, n), dtype=np.float64)
    else:
        A_chunks = None

    # Scatter les morceaux
    A_local = comm.scatter(A_chunks, root=0)

    scatter_end = time.time()
    if rank == 0:
        metrics.communication_time += (scatter_end - scatter_start)

    # Phase 3: Calcul local
    calc_start = time.time()
    local_result = A_local @ v.astype(np.float64)
    calc_end = time.time()
    if rank == 0:
        metrics.computation_time = calc_end - calc_start

    # Phase 4: Collecte des résultats
    gather_start = time.time()
    all_results = comm.gather(local_result, root=0)
    gather_end = time.time()

    if rank == 0:
        metrics.communication_time += (gather_end - gather_start)
        # Concaténer les résultats
        result = np.concatenate(all_results) if all_results else np.array([])
    else:
        result = None

    synchronize(comm)
    end_time = time.time()

    if rank == 0:
        metrics.parallel_time = end_time - start_time

    return result, metrics


def test_single_size(comm, rank, size, n):
    """
    Teste une seule taille de matrice

    Args:
        comm: Communicateur MPI
        rank: Rang du processus
        size: Nombre total de processus
        n: Taille de la matrice

    Returns:
        PerformanceMetrics: Métriques du test
    """
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"TEST AVEC MATRICE {n}x{n}".center(60))
        print(f"{'='*60}")

    # Charger ou générer la matrice
    if rank == 0:
        A, v = load_matrix_and_vector(n, rank)
        if A is None:
            A, v = generate_matrix_and_vector(n, rank)
            save_matrix_and_vector(A, v, n, rank)
        # Convertir en float64 pour les calculs
        A = A.astype(np.float64)
        v = v.astype(np.float64)
    else:
        A = None
        v = None

    # Broadcast des données
    A = broadcast_data(comm, A, root=0)
    v = broadcast_data(comm, v, root=0)

    # Calcul séquentiel de référence
    if rank == 0:
        print("\nCalcul sequentiel de reference...")
        seq_result, seq_time = sequential_compute(A, v)
        print(f"  Temps: {seq_time:.4f} secondes")
    else:
        seq_time = None

    # Broadcast du temps séquentiel
    seq_time = broadcast_data(comm, seq_time, root=0)

    # Calcul parallèle
    if rank == 0:
        print("\nCalcul parallele MPI...")

    parallel_result, metrics = run_parallel_computation(comm, rank, size, A, v)
    metrics.sequential_time = seq_time

    if rank == 0:
        print(f"  Temps: {metrics.parallel_time:.4f} secondes")

        if metrics.parallel_time > 0:
            speedup = metrics.sequential_time / metrics.parallel_time
            print(f"  Speedup: {speedup:.2f}x")

        # Vérification des résultats
        if verify_results(parallel_result, seq_result):
            print("\nVERIFICATION: Resultats corrects")
        else:
            print("\nVERIFICATION: Difference detectee")
            diff = np.abs(parallel_result - seq_result)
            print(f"  Difference maximale: {np.max(diff)}")

        # Afficher le rapport détaillé
        metrics_dict = metrics.calculate_metrics()
        print_detailed_report(metrics_dict)

        # Sauvegarder en CSV avec pandas
        df_result = pd.DataFrame([metrics_dict])
        df_result.to_csv(f"data/test_result_{n}.csv", index=False)
        print(f"\n  Resultat sauvegarde dans data/test_result_{n}.csv")

    return metrics


def test_multiple_sizes(comm, rank, size):
    """
    Exécute une suite de tests avec différentes tailles

    Args:
        comm: Communicateur MPI
        rank: Rang du processus
        size: Nombre total de processus

    Returns:
        pandas.DataFrame: DataFrame contenant tous les résultats
    """
    # Tailles prédéfinies pour les tests
    test_sizes = [400, 800, 1200, 1600, 2000]
    all_results = []

    if rank == 0:
        print("\n" + "=" * 60)
        print("SUITE DE TESTS AUTOMATIQUE".center(60))
        print("=" * 60)
        print("\nTailles a tester:", " -> ".join(str(s) for s in test_sizes))
        print("\nExecution des tests...\n")

    for n in test_sizes:
        if rank == 0:
            print(f"\nTest n = {n}")
            print("-" * 40)

        # Charger ou générer la matrice
        if rank == 0:
            A, v = load_matrix_and_vector(n, rank)
            if A is None:
                A, v = generate_matrix_and_vector(n, rank)
                save_matrix_and_vector(A, v, n, rank)
            A = A.astype(np.float64)
            v = v.astype(np.float64)
        else:
            A = None
            v = None

        # Broadcast des données
        A = broadcast_data(comm, A, root=0)
        v = broadcast_data(comm, v, root=0)

        # Calcul séquentiel
        if rank == 0:
            print("  Calcul sequentiel...", end=" ", flush=True)
            seq_result, seq_time = sequential_compute(A, v)
            print(f"Termine ({seq_time:.3f}s)")

        seq_time = broadcast_data(comm, seq_time if rank == 0 else None, root=0)

        # Calcul parallèle
        if rank == 0:
            print("  Calcul parallele...", end=" ", flush=True)

        parallel_result, metrics = run_parallel_computation(comm, rank, size, A, v)
        metrics.sequential_time = seq_time

        if rank == 0:
            print(f"Termine ({metrics.parallel_time:.3f}s)")

            if metrics.parallel_time > 0:
                speedup = seq_time / metrics.parallel_time
                print(f"  Speedup: {speedup:.2f}x")

            if verify_results(parallel_result, seq_result):
                print("  Resultat: Correct")
            else:
                print("  Resultat: Erreur detectee")

            metrics_dict = metrics.calculate_metrics()
            all_results.append(metrics_dict)

    if rank == 0 and all_results:
        # Créer un DataFrame pandas
        df_results = pd.DataFrame(all_results)

        # Afficher le tableau comparatif
        print_comparison_table([(row['size'], row) for _, row in df_results.iterrows()])

        # Sauvegarder le DataFrame complet en CSV
        df_results.to_csv(f"data/performance_{size}procs.csv", index=False)

        # Sauvegarder aussi un résumé
        summary = df_results[['size', 'sequential_time', 'parallel_time',
                              'speedup', 'efficiency']].copy()
        summary.to_csv(f"data/performance_summary_{size}procs.csv", index=False)

        print(f"\nResultats sauvegardes dans:")
        print(f"  - data/performance_{size}procs.csv (complet)")
        print(f"  - data/performance_summary_{size}procs.csv (resume)")
        print(f"\nDataFrame pandas:")
        print(df_results.to_string())

        return df_results

    return None


def analyze_results_with_pandas(rank=0):
    """
    Analyse les résultats sauvegardés avec pandas

    Args:
        rank: Rang MPI
    """
    if rank == 0:
        print("\n" + "=" * 60)
        print("ANALYSE DES RESULTATS AVEC PANDAS".center(60))
        print("=" * 60)

        # Charger les résultats
        try:
            df = pd.read_csv("data/performance_*procs.csv")

            print("\nStatistiques descriptives:")
            print(df.describe())

            print("\nCorrelation entre taille et speedup:")
            correlation = df['size'].corr(df['speedup'])
            print(f"  Coefficient de correlation: {correlation:.4f}")

            print("\nMeilleure performance par taille:")
            best = df.loc[df['speedup'].idxmax()]
            print(f"  Taille: {best['size']}")
            print(f"  Speedup: {best['speedup']:.2f}x")
            print(f"  Efficacite: {best['efficiency']:.1%}")

        except Exception as e:
            print(f"  Aucun resultat trouve: {e}")


def print_menu(rank):
    """
    Affiche le menu principal

    Args:
        rank: Rang du processus

    Returns:
        str: Choix de l'utilisateur
    """
    if rank == 0:
        print("\n" + "-" * 40)
        print("MENU PRINCIPAL")
        print("-" * 40)
        print("  [1] Test avec une seule taille (400 - 3000)")
        print("  [2] Suite de tests automatique (400 a 2000)")
        print("  [3] Voir les matrices disponibles")
        print("  [4] Exporter les infos des matrices en CSV")
        print("  [5] Nettoyer les fichiers de donnees")
        print("  [6] Quitter")
        print("-" * 40)

        return input("\nVotre choix (1-6): ").strip()
    return None


def main():
    """
    Fonction principale du programme
    """
    # Initialisation MPI
    comm, rank, size = get_mpi()

    # Afficher l'en-tête sur le processus principal
    if rank == 0:
        print_header(0, size)
        ensure_data_directory()
        print(f"\nNote: Utilisation de {size} processus MPI")
        print(f"  Format des donnees: CSV (compatible pandas)")

    # Boucle principale du menu
    while True:
        choice = print_menu(rank)
        choice = broadcast_data(comm, choice, root=0)

        # Test avec une seule taille
        if choice == "1":
            if rank == 0:
                while True:
                    try:
                        n = int(input("\nEntrez la taille de la matrice (400-3000): "))
                        if 400 <= n <= 3000:
                            break
                        else:
                            print("  Erreur: La taille doit etre entre 400 et 3000")
                    except ValueError:
                        print("  Erreur: Veuillez entrer un nombre entier")
            else:
                n = None

            n = broadcast_data(comm, n, root=0)
            test_single_size(comm, rank, size, n)

        # Suite de tests automatique
        elif choice == "2":
            test_multiple_sizes(comm, rank, size)

        # Voir les matrices disponibles
        elif choice == "3":
            if rank == 0:
                matrices = list_available_matrices(rank)
                if matrices:
                    print("\nMATRICES DISPONIBLES:")
                    df_info = pd.DataFrame({'size': matrices})
                    print(df_info.to_string(index=False))

                    # Afficher les informations de la plus grande matrice
                    largest = max(matrices)
                    df_stats = get_matrix_info_dataframe(largest, rank)
                    if df_stats is not None:
                        print(f"\nInformations matrice {largest}x{largest}:")
                        print(df_stats.to_string(index=False))
                else:
                    print("\nAucune matrice sauvegardee.")
                    print("  Generez d'abord des matrices avec les options 1 ou 2")

            if rank == 0:
                input("\nAppuyez sur Entree pour continuer...")

        # Exporter les infos des matrices
        elif choice == "4":
            if rank == 0:
                df_info = export_all_matrices_info(rank)
                if df_info is not None:
                    print("\nInformations exportees:")
                    print(df_info.to_string())
                    print("\nFichier sauvegarde: data/matrices_info.csv")

            if rank == 0:
                input("\nAppuyez sur Entree pour continuer...")

        # Nettoyer les fichiers
        elif choice == "5":
            if rank == 0:
                confirm = input("\nSupprimer tous les fichiers de donnees? (o/N): ").strip().lower()
                if confirm == 'o':
                    matrices = list_available_matrices(rank)
                    for m in matrices:
                        delete_matrix_files(m, rank)
                    print("  Tous les fichiers ont ete supprimes")

        # Quitter
        elif choice == "6":
            if rank == 0:
                print("\nAu revoir")
            break

        # Choix invalide
        else:
            if rank == 0:
                print("\nChoix invalide")

        # Pause avant de revenir au menu
        if rank == 0 and choice not in ["3", "4", "5", "6"]:
            input("\nAppuyez sur Entree pour continuer...")

    # Fin du programme
    if rank == 0:
        print("\n" + "=" * 80)
        print("FIN DU PROGRAMME".center(80))
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
