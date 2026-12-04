import json
from os import path
from glob import glob
from concurrent.futures import ThreadPoolExecutor
from numpy import array, concatenate, argsort, fromiter, int64

def check_folder_exists(folder_path):
    """
    Check if folder exists
    """

    return path.isdir(folder_path)

def load_json(file_path):
    """Load json file"""

    with open(file_path, 'r') as file:
        return json.load(file)

def read_mapping(mapping_folder):
    """
    Read mapping with multi-threads
    """

    # Get the list of JSON files
    json_files = glob(path.join(mapping_folder, "*.json"))

    if len(json_files) == 0:
        return array([]), array([])

    # Load JSON files in parallel, directly into integer arrays (no big merged dict)
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(load_json_as_arrays, json_files))

    indices = concatenate([r[0] for r in results])
    ref_indices = concatenate([r[1] for r in results])

    # Sort on input row index
    order = argsort(indices, kind='stable')

    return indices[order], ref_indices[order]


def load_json_as_arrays(file_path):
    """Load mapping json file as (keys, values) integer arrays"""

    mapping = load_json(file_path)
    keys = fromiter(map(int, mapping.keys()), dtype=int64, count=len(mapping))
    values = fromiter(mapping.values(), dtype=int64, count=len(mapping))
    return keys, values