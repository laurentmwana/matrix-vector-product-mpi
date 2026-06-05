from mpi4py import MPI

comm = MPI.COMM_WORLD
print("rank =", comm.Get_rank(), "size =", comm.Get_size())
