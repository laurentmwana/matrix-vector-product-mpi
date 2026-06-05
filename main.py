import numpy as np

from modules.mpi import get_mpi
from modules.data import generate_random_matrix, input_matrix
from modules.compute import local_compute
from modules.io import choose_mode


def main():
    comm, rank, size = get_mpi()

    n = 4  # petite taille pour démo interactive

    # =========================================================
    # 1. INTRODUCTION (uniquement rank 0)
    # =========================================================
    if rank == 0:
        print("\n" + "=" * 60)
        print("   MULTIPLICATION MATRICE-VECTEUR MPI".center(60))
        print("=" * 60)
        print(f"  • Nombre de processus MPI : {size}")
        print(f"  • Taille du problème      : {n} x {n}")
        print("=" * 60 + "\n")

    # =========================================================
    # 2. CHOIX DE L'UTILISATEUR
    # =========================================================
    mode = None

    if rank == 0:
        print("Sélection du mode d'exécution :")
        print("  [1] Génération automatique (entiers aléatoires)")
        print("  [2] Saisie manuelle\n")
        mode = choose_mode()

    mode = comm.bcast(mode, root=0)

    # =========================================================
    # 3. INITIALISATION DES DONNÉES
    # =========================================================
    A = None
    v = None
    expected = None

    if mode == "1":
        if rank == 0:
            print("\n[✓] Génération automatique des données...")
            A, v = generate_random_matrix(n)

            print("\n" + "─" * 60)
            print("MATRICE A GÉNÉRÉE :")
            print("─" * 60)
            for row in A:
                print("  " + "  ".join(f"{val:6d}" for val in row))

            print("\n" + "─" * 60)
            print("VECTEUR v GÉNÉRÉ :")
            print("─" * 60)
            print("  " + "  ".join(f"{val:6d}" for val in v))

            expected = A @ v
            print("\n[✓] Résultat de référence calculé (NumPy)")

    elif mode == "2":
        if rank == 0:
            print("\n[✓] Mode saisie manuelle")
            print("─" * 60)

            A, v = input_matrix(n, rank)

            print("\n[✓] Données enregistrées avec succès")
            expected = A @ v

    else:
        if rank == 0:
            print("\n[✗] ERREUR : Choix invalide. Veuillez relancer le programme.\n")
        exit()

    # =========================================================
    # 4. DISTRIBUTION MPI
    # =========================================================
    v = comm.bcast(v, root=0)

    local_rows = n // size

    A_local = np.empty((local_rows, n), dtype=np.int64)

    if rank == 0:
        print("\n" + "─" * 60)
        print("DISTRIBUTION MPI DES DONNÉES :")
        print("─" * 60)
        print(f"  • Diffusion du vecteur v à tous les processus...")
        print(f"  • Dispersion de la matrice A sur {size} processus...")

    comm.Scatter(A, A_local, root=0)

    # =========================================================
    # 5. CALCUL PARALLÈLE
    # =========================================================
    local_result = local_compute(A_local, v)

    if rank == 0:
        print(f"  • Calcul local effectué sur chaque processus\n")

    # =========================================================
    # 6. COLLECTE DES RÉSULTATS
    # =========================================================
    if rank == 0:
        result = np.empty(n, dtype=np.int64)
    else:
        result = None

    comm.Gather(local_result, result, root=0)

    # =========================================================
    # 7. AFFICHAGE FINAL
    # =========================================================
    if rank == 0:
        print("=" * 60)
        print("RÉSULTAT FINAL".center(60))
        print("=" * 60)

        print("\n• Résultat parallèle MPI :")
        print("  " + "  ".join(f"{val:6d}" for val in result))

        print("\n• Résultat de référence (NumPy) :")
        print("  " + "  ".join(f"{val:6d}" for val in expected))

        print("\n" + "=" * 60)
        print("VÉRIFICATION".center(60))
        print("=" * 60)

        if np.array_equal(result, expected):
            print("\n  [✓] SUCCÈS : Le calcul parallèle est CORRECT")
            print("      • Tous les éléments correspondent (égalité entière)\n")
        else:
            print("\n  [✗] ERREUR : Divergence détectée")
            print("      • Différences entre les résultats parallèle et séquentiel\n")
            diff = np.abs(result - expected)
            print(f"  • Différence absolue maximale : {np.max(diff)}")
            print()

        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
