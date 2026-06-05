"""
Module d'initialisation du package modules
"""

from .mpi import get_mpi, synchronize, broadcast_data, scatter_matrix, gather_results
from .compute import local_compute, sequential_compute, verify_results
from .data_generator import generate_matrix_and_vector, get_matrix_info, generate_test_matrices
from .matrix_manager import (
    load_matrix_and_vector, save_matrix_and_vector,
    list_available_matrices, ensure_data_directory,
    delete_matrix_files, save_performance_results_csv,
    load_performance_results_csv
)
from .performance_metrics import (
    PerformanceMetrics, print_detailed_report,
    print_comparison_table, print_header, save_metrics_to_csv
)

__all__ = [
    'get_mpi',
    'synchronize',
    'broadcast_data',
    'scatter_matrix',
    'gather_results',
    'local_compute',
    'sequential_compute',
    'verify_results',
    'generate_matrix_and_vector',
    'get_matrix_info',
    'generate_test_matrices',
    'load_matrix_and_vector',
    'save_matrix_and_vector',
    'list_available_matrices',
    'ensure_data_directory',
    'delete_matrix_files',
    'save_performance_results_csv',
    'load_performance_results_csv',
    'PerformanceMetrics',
    'print_detailed_report',
    'print_comparison_table',
    'print_header',
    'save_metrics_to_csv'
]
