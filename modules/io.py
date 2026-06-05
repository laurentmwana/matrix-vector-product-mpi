def choose_mode():
    print("\n=== MPI Matrix-Vector Product ===")
    print("1. Génération aléatoire")
    print("2. Saisie utilisateur")

    choice = input("Choix (1/2): ")
    return choice.strip()
