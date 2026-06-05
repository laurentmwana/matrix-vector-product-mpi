import numpy as np


def generate_random_matrix(n):
    return np.random.randint(0, 100, (n, n)), np.random.randint(0, 100, n)

def input_matrix(n, rank):
    """
    L'utilisateur saisit uniquement sur rank 0
    Saisie guidée : ligne 1 colonne 1, ligne 1 colonne 2, etc.
    """
    if rank == 0:
        print("\n--- Saisie de la matrice A (valeurs entières uniquement) ---")
        A = []
        for i in range(n):
            row = []
            for j in range(n):
                while True:
                    try:
                        val = int(input(f"  Ligne {i+1}, colonne {j+1} : "))
                        row.append(val)
                        break
                    except ValueError:
                        print("    Erreur : veuillez saisir un nombre ENTIER (pas de virgule/flottant)")
            A.append(row)

        print("\n--- Saisie du vecteur v (valeurs entières uniquement) ---")
        v = []
        for i in range(n):
            while True:
                try:
                    val = int(input(f"  v[{i+1}] : "))
                    v.append(val)
                    break
                except ValueError:
                    print("    Erreur : veuillez saisir un nombre ENTIER (pas de virgule/flottant)")

        # Affichage récapitulatif
        print("\n" + "="*50)
        print("RÉCAPITULATIF DE VOTRE SAISIE :")
        print("="*50)
        print("\nMatrice A :")
        for row in A:
            print("  ", "  ".join(f"{val:4d}" for val in row))
        print("\nVecteur v :")
        print("  ", "  ".join(f"{val:4d}" for val in v))
        print("="*50)

        return np.array(A), np.array(v)
    else:
        return None, None
