#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module de calcul et d'affichage des métriques de performance
"""

import numpy as np
import csv


class PerformanceMetrics:
    """
    Classe pour calculer et stocker les métriques de performance du calcul parallèle
    """

    def __init__(self):
        """
        Initialise un objet PerformanceMetrics avec des valeurs par défaut
        """
        self.reset()

    def reset(self):
        """
        Réinitialise toutes les métriques à leurs valeurs par défaut
        """
        self.size = 0                 # Taille de la matrice
        self.num_processes = 1        # Nombre de processus MPI
        self.sequential_time = 0.0    # Temps d'exécution séquentiel (NumPy)
        self.parallel_time = 0.0      # Temps d'exécution parallèle (MPI)
        self.communication_time = 0.0 # Temps de communication
        self.computation_time = 0.0   # Temps de calcul pur

    def calculate_metrics(self):
        """
        Calcule toutes les métriques de performance à partir des attributs

        Returns:
            dict: Dictionnaire contenant toutes les métriques calculées:
                - size: Taille de la matrice
                - num_processes: Nombre de processus
                - sequential_time: Temps séquentiel
                - parallel_time: Temps parallèle
                - speedup: Accélération (Speedup = T_seq / T_par)
                - efficiency: Efficacité (Speedup / p)
                - time_saved: Gain de temps absolu
                - overhead: Surcharge parallèle
                - communication_ratio: Ratio communication (si disponible)
                - computation_ratio: Ratio calcul (si disponible)
                - gflops_sequential: Performance séquentielle en GFLOPS
                - gflops_parallel: Performance parallèle en GFLOPS
        """
        metrics = {
            'size': self.size,
            'num_processes': self.num_processes,
            'sequential_time': self.sequential_time,
            'parallel_time': self.parallel_time
        }

        # Calcul de l'accélération et de l'efficacité
        if self.parallel_time > 0:
            metrics['speedup'] = self.sequential_time / self.parallel_time
            metrics['efficiency'] = metrics['speedup'] / self.num_processes
        else:
            metrics['speedup'] = 0.0
            metrics['efficiency'] = 0.0

        # Calcul du gain de temps et de la surcharge
        metrics['time_saved'] = self.sequential_time - self.parallel_time
        metrics['overhead'] = (self.parallel_time * self.num_processes) - self.sequential_time

        # Ratios de communication/computation
        if self.communication_time > 0 and self.parallel_time > 0:
            metrics['communication_ratio'] = self.communication_time / self.parallel_time
            metrics['computation_ratio'] = self.computation_time / self.parallel_time

        # Calcul des GFLOPS (Giga Floating Point Operations Per Second)
        if self.size > 0:
            flops = 2 * self.size * self.size  # n² multiplications + n² additions
            if self.sequential_time > 0:
                metrics['gflops_sequential'] = flops / (self.sequential_time * 1e9)
            else:
                metrics['gflops_sequential'] = 0.0

            if self.parallel_time > 0:
                metrics['gflops_parallel'] = flops / (self.parallel_time * 1e9)
            else:
                metrics['gflops_parallel'] = 0.0

        return metrics

    def get_performance_grade(self):
        """
        Évalue la qualité des performances

        Returns:
            tuple: (note, description) où note est 'EXCELLENT', 'BIEN', 'ACCEPTABLE' ou 'FAIBLE'
        """
        metrics = self.calculate_metrics()
        efficiency = metrics.get('efficiency', 0)

        if efficiency >= 0.8:
            return "EXCELLENT", "Tres bonne efficacite parallele"
        elif efficiency >= 0.6:
            return "BIEN", "Bonne efficacite parallele"
        elif efficiency >= 0.4:
            return "ACCEPTABLE", "Efficacite moderee"
        else:
            return "FAIBLE", "Faible efficacite, verifiez les goulots"


def print_detailed_report(metrics):
    """
    Affiche un rapport détaillé des performances

    Args:
        metrics: Dictionnaire des métriques (retour de calculate_metrics())
    """
    print("\n" + "=" * 80)
    print("RAPPORT DETAILLE DES PERFORMANCES".center(80))
    print("=" * 80)

    print(f"\nPARAMETRES:")
    print(f"  Taille de la matrice       : {metrics['size']} x {metrics['size']}")
    print(f"  Nombre de processus        : {metrics['num_processes']}")

    print(f"\nTEMPS D'EXECUTION:")
    print(f"  Temps sequentiel (NumPy)   : {metrics['sequential_time']:.4f} secondes")
    print(f"  Temps parallele (MPI)      : {metrics['parallel_time']:.4f} secondes")
    print(f"  Gain de temps absolu       : {metrics['time_saved']:.4f} secondes")
    print(f"  Surcharge parallele        : {metrics['overhead']:.4f} secondes")

    print(f"\nACCELERATION ET EFFICACITE:")
    print(f"  Speedup (acceleration)     : {metrics['speedup']:.2f}x")
    print(f"  Efficacite parallele       : {metrics['efficiency']:.1%}")

    if 'communication_ratio' in metrics:
        print(f"\nDETAIL DES TEMPS PARALLELES:")
        print(f"  Calcul effectif           : {metrics['computation_ratio']:.1%}")
        print(f"  Communication             : {metrics['communication_ratio']:.1%}")

    print(f"\nPERFORMANCE BRUTE:")
    print(f"  Sequentiel (GFLOPS)        : {metrics['gflops_sequential']:.2f}")
    print(f"  Parallele (GFLOPS)         : {metrics['gflops_parallel']:.2f}")

    # Évaluation
    grade, description = _get_performance_grade(metrics['efficiency'])
    print(f"\nEVALUATION: {grade}")
    print(f"  {description}")

    # Analyse de scalabilité
    if metrics['speedup'] >= metrics['num_processes'] * 0.8:
        print("  Scalabilite quasi-lineaire")
    elif metrics['speedup'] >= metrics['num_processes'] * 0.5:
        print("  Scalabilite acceptable")
    else:
        print("  Mauvaise scalabilite - la communication est probablement un goulot")

    print("=" * 80)


def print_comparison_table(results):
    """
    Affiche un tableau comparatif des résultats pour différentes tailles

    Args:
        results: Liste de tuples (taille, dict_metrics)
    """
    if not results:
        return

    print("\n" + "=" * 110)
    print("TABLEAU COMPARATIF DES PERFORMANCES".center(110))
    print("=" * 110)

    # En-tête du tableau
    print(f"\n{'Taille':<10} {'Temps Seq (s)':<15} {'Temps Par (s)':<15} "
          f"{'Speedup':<12} {'Efficacite':<12} {'GFLOPS Seq':<12} {'GFLOPS Par':<12}")
    print("-" * 110)

    # Lignes du tableau
    for n, metrics in results:
        seq_time = metrics.get('sequential_time', 0)
        par_time = metrics.get('parallel_time', 0)
        speedup = metrics.get('speedup', 0)
        efficiency = metrics.get('efficiency', 0)
        gflops_seq = metrics.get('gflops_sequential', 0)
        gflops_par = metrics.get('gflops_parallel', 0)

        print(f"{n:<10} {seq_time:>10.4f} s   {par_time:>10.4f} s   "
              f"{speedup:>9.2f}x   {efficiency:>9.1%}   "
              f"{gflops_seq:>10.2f}   {gflops_par:>10.2f}")

    print("=" * 110)

    # Résumé des meilleures performances
    best_speedup = max(results, key=lambda x: x[1].get('speedup', 0))
    best_efficiency = max(results, key=lambda x: x[1].get('efficiency', 0))

    print(f"\nRESUME:")
    print(f"  Meilleure acceleration: {best_speedup[0]}x{best_speedup[0]} -> "
          f"{best_speedup[1].get('speedup', 0):.2f}x")
    print(f"  Meilleure efficacite: {best_efficiency[0]}x{best_efficiency[0]} -> "
          f"{best_efficiency[1].get('efficiency', 0):.1%}")


def print_header(problem_size, num_processes):
    """
    Affiche l'en-tête du programme

    Args:
        problem_size: Taille du problème (n)
        num_processes: Nombre de processus MPI
    """
    print("\n" + "=" * 80)
    print("MULTIPLICATION MATRICE-VECTEUR MPI - TEST DE PERFORMANCE".center(80))
    print("=" * 80)
    print(f"\n  Nombre de processus MPI : {num_processes}")
    print(f"  Tailles disponibles     : 400 a 3000")
    print("  Mode : Generation/sauvegarde automatique")
    print("=" * 80)


def save_metrics_to_csv(metrics_list, filename="performance_metrics.csv", rank=0):
    """
    Sauvegarde une liste de métriques au format CSV

    Args:
        metrics_list: Liste de dictionnaires de métriques
        filename: Nom du fichier CSV
        rank: Rang MPI

    Returns:
        bool: True si la sauvegarde a réussi
    """
    if rank == 0 and metrics_list:
        import os
        if not os.path.exists("data"):
            os.makedirs("data")

        with open(f"data/{filename}", 'w', newline='') as csvfile:
            if metrics_list:
                fieldnames = metrics_list[0].keys()
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(metrics_list)

        print(f"  Metriques sauvegardees dans data/{filename}")
        return True
    return False


def _get_performance_grade(efficiency):
    """
    Retourne une note basée sur l'efficacité (fonction interne)

    Args:
        efficiency: Valeur d'efficacité (0-1)

    Returns:
        tuple: (grade, description)
    """
    if efficiency >= 0.8:
        return "EXCELLENT", "Tres bonne efficacite parallele"
    elif efficiency >= 0.6:
        return "BIEN", "Bonne efficacite parallele"
    elif efficiency >= 0.4:
        return "ACCEPTABLE", "Efficacite moderee"
    else:
        return "FAIBLE", "Faible efficacite, verifiez les goulots"
